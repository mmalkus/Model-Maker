import { randomBytes } from 'node:crypto'
import * as path from 'node:path'
import * as vscode from 'vscode'
import { type Backend, type BackendManager } from './backend'
import { attachBridge } from './bridge'
import type { Discovery } from './discovery'

export const VIEW_TYPE = 'modelmaker.model'

// A file event this soon after the canvas saved is that save, not an
// outside edit.
const OWN_SAVE_WINDOW_MS = 3000

/** The canvas for a project's model.json. The backend is the source of
 * truth: it loads the project, the canvas edits it through the API, and its
 * autosave (or Save) writes model.json -- so the editor itself is read-only
 * as far as VS Code's document model goes. */
export class ModelEditorProvider implements vscode.CustomReadonlyEditorProvider {
  // Open canvases, by project folder: restarted backends re-render them,
  // and Model-Maker: Save goes to the active one.
  private readonly panels = new Map<string, Set<vscode.WebviewPanel>>()
  // Folders whose backend a canvas asked to have restarted, being done now.
  private readonly recovering = new Set<string>()
  private active: vscode.WebviewPanel | undefined
  private lastActive: vscode.WebviewPanel | undefined
  // The blocks selected on each folder's canvas, for the Agent view.
  private readonly selections = new Map<string, string[]>()
  private readonly canvasEmitter = new vscode.EventEmitter<void>()
  /** Fires when a canvas opens, closes or comes to the front. */
  readonly onDidChangeCanvas = this.canvasEmitter.event

  constructor(
    private readonly context: vscode.ExtensionContext,
    private readonly backends: BackendManager,
    private readonly log: vscode.OutputChannel,
    private readonly discovery?: Discovery,
  ) {
    context.subscriptions.push(
      backends.onDidRestart(async (folder) => {
        for (const panel of this.panels.get(folder) ?? []) await this.render(panel, folder)
      }),
    )
  }

  static register(context: vscode.ExtensionContext, backends: BackendManager, log: vscode.OutputChannel, discovery?: Discovery) {
    const provider = new ModelEditorProvider(context, backends, log, discovery)
    context.subscriptions.push(
      vscode.window.registerCustomEditorProvider(VIEW_TYPE, provider, {
        // The canvas's own state (selection, viewport, open panels) survives
        // switching tabs; rebuilding it from the backend would lose it.
        webviewOptions: { retainContextWhenHidden: true },
        supportsMultipleEditorsPerDocument: false,
      }),
    )
    return provider
  }

  /** Asks the active canvas to save (Model-Maker: Save, Ctrl/Cmd-S). */
  saveActive() {
    this.active?.webview.postMessage({ kind: 'event', name: 'save' })
  }

  /** The project the chat tools act on: the active canvas's, else the one
   * last active, else the only one open. */
  activeProject(): string | undefined {
    if (this.active) return this.folderOf(this.active)
    if (this.lastActive && this.folderOf(this.lastActive)) return this.folderOf(this.lastActive)
    const open = [...this.panels.entries()].filter(([, set]) => set.size > 0)
    return open.length === 1 ? open[0][0] : undefined
  }

  /** The library tab's opener (library.ts), for the canvas's Library button. */
  onOpenLibrary?: (folder: string, view: unknown) => void

  /** The Agent view's hooks (agent.ts): a canvas's selection changed, its
   * Build with AI button, and whether a folder's backend holds work that
   * model.json doesn't (a running build's, or one that couldn't be saved)
   * -- reopening the canvas must not reload the project. */
  onSelection?: (folder: string, ids: string[]) => void
  onOpenAgent?: () => void
  holdsWork?: (folder: string) => Promise<boolean>

  selection(folder: string): string[] {
    return this.selections.get(folder) ?? []
  }

  isOpen(folder: string): boolean {
    return !!this.panels.get(folder)?.size
  }

  /** Sends an event to a folder's canvases; false when none is open. */
  postToCanvas(folder: string, name: string, data?: unknown): boolean {
    const panels = this.panels.get(folder)
    for (const panel of panels ?? []) panel.webview.postMessage({ kind: 'event', name, data })
    return !!panels?.size
  }

  /** Brings a folder's canvas to the front. */
  revealCanvas(folder: string) {
    const panel = [...(this.panels.get(folder) ?? [])][0]
    panel?.reveal(panel.viewColumn)
  }

  /** Re-reads the graph in a folder's canvases (after a chat tool edit). */
  refresh(folder: string) {
    for (const panel of this.panels.get(folder) ?? []) panel.webview.postMessage({ kind: 'event', name: 'refresh' })
  }

  private folderOf(panel: vscode.WebviewPanel): string | undefined {
    for (const [folder, set] of this.panels) if (set.has(panel)) return folder
    return undefined
  }

  openCustomDocument(uri: vscode.Uri): vscode.CustomDocument {
    return { uri, dispose: () => {} }
  }

  async resolveCustomEditor(document: vscode.CustomDocument, panel: vscode.WebviewPanel): Promise<void> {
    const folder = path.resolve(path.dirname(document.uri.fsPath))
    const set = this.panels.get(folder) ?? new Set()
    set.add(panel)
    this.panels.set(folder, set)
    this.active = this.lastActive = panel

    let lastSave = 0
    const watcher = vscode.workspace.createFileSystemWatcher(new vscode.RelativePattern(vscode.Uri.file(folder), 'model.json'))
    const disposables: vscode.Disposable[] = [
      watcher,
      attachBridge(panel.webview, folder, {
        onSaved: () => (lastSave = Date.now()),
        onPost: (name, data) => {
          if (name === 'openLibrary') this.onOpenLibrary?.(folder, data)
          if (name === 'openAgent') this.onOpenAgent?.()
          if (name === 'selection') {
            const ids = (data as { ids: string[] }).ids
            this.selections.set(folder, ids)
            this.onSelection?.(folder, ids)
          }
          if (name === 'backendLost') void this.recover(panel, folder, Boolean((data as { manual?: boolean } | undefined)?.manual))
        },
      }),
      watcher.onDidChange(() => this.changedOnDisk(folder, panel, () => Date.now() - lastSave < OWN_SAVE_WINDOW_MS)),
      panel.onDidChangeViewState(() => {
        if (panel.active) {
          this.active = this.lastActive = panel
          this.discovery?.touch(folder)
        } else if (this.active === panel) this.active = undefined
        this.canvasEmitter.fire()
      }),
    ]
    panel.onDidDispose(() => {
      disposables.forEach((d) => d.dispose())
      set.delete(panel)
      if (set.size === 0) this.discovery?.withdraw(folder)
      if (this.active === panel) this.active = undefined
      if (this.lastActive === panel) this.lastActive = undefined
      if (set.size === 0) this.selections.delete(folder)
      // Before the release, so the Agent view can keep a building backend.
      this.canvasEmitter.fire()
      this.backends.release(folder)
    })
    this.canvasEmitter.fire()

    panel.webview.html = loadingHtml(`Starting the Model-Maker backend for ${path.basename(folder)}…`)
    await this.render(panel, folder, true, async () => !(await this.holdsWork?.(folder)))
  }

  /** The canvas can't reach its backend: it was stopped (VS Code
   * restarting the extension after an update, say), never came up, the
   * page points at an old one -- or it's alive but too busy to answer (a
   * big run swapping). A gone backend is started again; a live one is never
   * reloaded from disk, which would drop the canvas's unsaved edits, undo
   * history and results: the page is only re-pointed at it when it answers,
   * and restarted only when the user asks (`manual`, the canvas's Restart
   * backend button), after confirming. */
  private async recover(panel: vscode.WebviewPanel, folder: string, manual = false) {
    if (this.recovering.has(folder)) return
    this.recovering.add(folder)
    const name = path.basename(folder)
    try {
      const state = await this.backends.state(folder)
      if (state === 'stopped') {
        this.log.appendLine(`[${name}] the canvas's backend stopped; starting a new one`)
        await this.backends.restart(folder) // re-renders every panel on the folder (onDidRestart)
      } else if (state === 'none') {
        // This panel's hold on it went with it: take a new one (released
        // when the panel closes). The project loads from disk, as on open.
        this.log.appendLine(`[${name}] the canvas has no backend; starting one`)
        await this.render(panel, folder, true)
      } else if (await this.backends.answers(folder)) {
        // Alive and answering: the page has the wrong address. Re-point it;
        // the project stays as the backend holds it.
        this.log.appendLine(`[${name}] the canvas lost its backend's address; reconnecting it`)
        await this.render(panel, folder, false, false)
      } else if (manual) {
        const choice = await vscode.window.showWarningMessage(
          `The Model-Maker backend for ${name} is running but not answering (busy, or out of memory). Restart it? ` +
            'Edits not saved to model.json and finished results kept in memory are lost.',
          { modal: true },
          'Restart',
        )
        if (choice === 'Restart') {
          this.log.appendLine(`[${name}] restarting the backend, which isn't answering, as asked`)
          await this.backends.restart(folder)
        }
      } else {
        this.log.appendLine(`[${name}] the backend is running but not answering; waiting for it`)
      }
    } finally {
      this.recovering.delete(folder)
    }
  }

  /** model.json changed on disk. The backend knows whether it still holds
   * what it last read or wrote: if so it was our own save, and nothing
   * happens. Otherwise the canvas reloads from the file, quietly when it has
   * no unsaved edits, and asks first when reloading would discard them. */
  private async changedOnDisk(folder: string, panel: vscode.WebviewPanel, ownSave: () => boolean) {
    if (ownSave()) return
    const name = `${path.basename(folder)}/model.json`
    let state: { changed: boolean; dirty: boolean }
    try {
      const backend = await this.backends.acquire(folder)
      try {
        state = await backend.json<{ changed: boolean; dirty: boolean }>('/project/disk_state')
      } finally {
        this.backends.release(folder)
      }
    } catch {
      // An older backend without /project/disk_state: ask, as before.
      state = { changed: true, dirty: true }
    }
    if (!state.changed) return
    if (state.dirty) {
      const choice = await vscode.window.showWarningMessage(
        `${name} was changed outside the canvas, which also has edits not saved yet. Reload from the file, discarding those edits?`,
        'Reload from File',
        'Keep My Edits',
      )
      if (choice !== 'Reload from File') return
    } else {
      vscode.window.setStatusBarMessage(`Model-Maker: reloaded ${name}, changed outside the canvas`, 5000)
    }
    panel.webview.postMessage({ kind: 'event', name: 'reload' })
  }

  /** Points the page at the folder's backend; with `load` (the default)
   * the backend first (re)loads the project from model.json. A function is
   * asked once this holds the backend. */
  private async render(panel: vscode.WebviewPanel, folder: string, first = false, load: boolean | (() => Promise<boolean>) = true) {
    let backend: Backend | undefined
    try {
      backend = await (first ? this.backends.acquire(folder) : this.backends.acquire(folder).finally(() => this.backends.release(folder)))
      if (typeof load === 'function' ? await load() : load) await backend.json('/project/load', { method: 'POST', body: { path: folder } })
    } catch (e) {
      // Restarted meanwhile: the restart renders the new one.
      if (backend?.stopped) return
      const message = e instanceof Error ? e.message : String(e)
      this.log.appendLine(`[${path.basename(folder)}] ${message}`)
      panel.webview.html = loadingHtml(`Couldn't start Model-Maker: ${message}`, true)
      return
    }
    // Restarted while this render waited: the restart renders (and
    // publishes) the new backend, and this one must not overwrite it.
    if (backend.stopped) return
    const media = vscode.Uri.joinPath(this.context.extensionUri, 'media', 'webview')
    panel.webview.options = {
      enableScripts: true,
      localResourceRoots: [media],
      // The backend listens on the extension host's machine; this forwards
      // the same port from the webview, local or remote (SSH, WSL, ...).
      portMapping: [{ webviewPort: backend.port, extensionHostPort: backend.port }],
    }
    const html = await webviewHtml(panel.webview, media, backend)
    if (backend.stopped) return
    panel.webview.html = html
    this.discovery?.publish(folder, backend.apiBase, backend.token, panel.active || first)
  }
}

/** The app's page for a webview on `backend`; `extra` goes into its
 * window.__MODELMAKER__ config (e.g. {view: 'library'}). */
export async function webviewHtml(webview: vscode.Webview, media: vscode.Uri, backend: Backend, extra: Record<string, unknown> = {}): Promise<string> {
  let html: string
  try {
    html = Buffer.from(await vscode.workspace.fs.readFile(vscode.Uri.joinPath(media, 'index.html'))).toString('utf8')
  } catch {
    return loadingHtml('The canvas bundle is missing from this build of the extension (media/webview).', true)
  }
  const nonce = randomBytes(16).toString('base64')
  const api = `http://127.0.0.1:${backend.port}`
  const csp = [
    "default-src 'none'",
    // The entry script by nonce; the chunks it imports come from media/.
    `script-src 'nonce-${nonce}' ${webview.cspSource}`,
    // React Flow and CodeMirror set inline styles.
    `style-src ${webview.cspSource} 'unsafe-inline'`,
    `img-src ${webview.cspSource} data: blob: ${api}`,
    `font-src ${webview.cspSource} data:`,
    `connect-src ${api}`,
  ].join('; ')
  // Escaped for an inline <script>: a value can't close the tag.
  const config = JSON.stringify({ apiBase: api, token: backend.token, ...extra }).replace(/</g, '\\u003c')
  const head = [
    `<base href="${webview.asWebviewUri(media)}/">`,
    `<meta http-equiv="Content-Security-Policy" content="${csp}">`,
    `<script nonce="${nonce}">window.__MODELMAKER__ = ${config}</script>`,
  ].join('\n    ')
  return html.replace('<head>', `<head>\n    ${head}`).replace(/<script type="module"/g, `<script nonce="${nonce}" type="module"`)
}

export function loadingHtml(message: string, error = false): string {
  const escaped = message.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]!)
  return `<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"></head>
<body style="font-family: var(--vscode-font-family); color: var(--vscode-${error ? 'errorForeground' : 'foreground'}); padding: 24px; white-space: pre-wrap">${escaped}${
    error ? '\n\nSee Model-Maker: Show Backend Log, then reopen the file or run Model-Maker: Restart Backend.' : ''
  }</body></html>`
}
