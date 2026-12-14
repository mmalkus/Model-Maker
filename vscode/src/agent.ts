import * as path from 'node:path'
import * as vscode from 'vscode'
import type { BackendManager } from './backend'
import { attachBridge } from './bridge'
import { loadingHtml, type ModelEditorProvider, VIEW_TYPE, webviewHtml } from './editor'

// Model-Maker's own AI builder in the sidebar: the same app
// (frontend/src/AgentPage.tsx) on the same backend as the canvas in front.
// The canvas and this view are separate pages, so what they share -- the
// selected blocks, "the build moved on", "show this report" -- passes
// through here.

export const AGENT_VIEW_ID = 'modelmaker.agent'

// A cursor past any build's events, to leave them out of the answer.
const NO_EVENTS = 1e9

// The phases a build doesn't leave (as in AgentPage.tsx).
const OVER = new Set(['done', 'done_with_errors', 'stopped', 'failed', 'discarded'])

/** The project the view shows: a build that isn't over keeps it where it
 * is; else it follows the canvas in front. One that ended with its canvas
 * closed (`unseen`) stays too, so its result is there to read, until
 * another canvas comes to the front. */
export function projectToShow(shown: string | undefined, live: boolean, unseen: boolean, front: string | undefined): string | undefined {
  return shown && (live || (unseen && !front)) ? shown : front
}

export class AgentView implements vscode.WebviewViewProvider, vscode.Disposable {
  private view: vscode.WebviewView | undefined
  private bridge: vscode.Disposable | undefined
  // The project shown, whose backend this view holds.
  private folder: string | undefined
  // Whether its backend started, so there is something to release.
  private hold: Promise<boolean> = Promise.resolve(false)
  // Its build isn't over.
  private live = false
  // Its build ended with its canvas closed.
  private unseen = false
  // Counts the pages shown: a slow start for one since replaced is dropped.
  private showing = 0
  // The next look at a build whose view is gone.
  private watching: NodeJS.Timeout | undefined

  constructor(
    private readonly context: vscode.ExtensionContext,
    private readonly backends: BackendManager,
    private readonly editor: ModelEditorProvider,
    private readonly log: vscode.OutputChannel,
    private readonly watchMs = 5000,
  ) {
    editor.onOpenAgent = () => this.reveal()
    editor.holdsWork = (folder) => this.holdsWork(folder)
    editor.onSelection = (folder, ids) => {
      if (folder === this.folder) this.post('selection', { ids })
    }
    context.subscriptions.push(
      editor.onDidChangeCanvas(() => this.follow()),
      backends.onDidRestart((folder) => {
        if (folder === this.folder) void this.restarted(folder)
      }),
    )
  }

  static register(context: vscode.ExtensionContext, backends: BackendManager, editor: ModelEditorProvider, log: vscode.OutputChannel): AgentView {
    const agent = new AgentView(context, backends, editor, log)
    context.subscriptions.push(
      agent,
      vscode.window.registerWebviewViewProvider(AGENT_VIEW_ID, agent, {
        // The build feed and a half-typed answer survive hiding the sidebar.
        webviewOptions: { retainContextWhenHidden: true },
      }),
    )
    return agent
  }

  async reveal() {
    await vscode.commands.executeCommand(`${AGENT_VIEW_ID}.focus`)
  }

  resolveWebviewView(view: vscode.WebviewView) {
    this.view = view
    view.onDidDispose(() => {
      if (this.view !== view) return
      this.view = undefined
      // VS Code does this to move the view to another side bar, too: a
      // build, or a result not read yet, waits for the new one.
      if (this.folder && (this.live || this.unseen)) this.detach(this.folder)
      else this.show(undefined)
    })
    const target = projectToShow(this.folder, this.live, this.unseen, this.editor.activeProject())
    if (target && target === this.folder) void this.reattach(target)
    else this.show(target)
  }

  /** The view is gone, moved or hidden, but its project's backend stays
   * held until the build is over. */
  private detach(folder: string) {
    const showing = ++this.showing
    this.bridge?.dispose()
    this.bridge = undefined
    void this.save(folder)
    this.watch(folder, showing)
  }

  /** With no page to say how the build goes, this asks the backend. */
  private watch(folder: string, showing: number) {
    this.watching = setTimeout(async () => {
      if (showing === this.showing && (await this.look(folder, showing))) this.watch(folder, showing)
    }, this.watchMs)
  }

  /** Saves the build's work so far, and lets go of it once it's over.
   * Returns whether to look again. */
  private async look(folder: string, showing: number): Promise<boolean> {
    let over: boolean
    try {
      const { build } = await (await this.backend(folder)).json<{ build: { phase: string } | null }>(`/agent/builds/current?cursor=${NO_EVENTS}`)
      over = !build || OVER.has(build.phase)
    } catch {
      return showing === this.showing
    }
    if (showing !== this.showing) return false
    if (!over) {
      await this.save(folder)
      return showing === this.showing
    }
    const tell = this.live && !this.editor.isOpen(folder)
    this.setBuild(false, false)
    this.unseen = true
    this.editor.postToCanvas(folder, 'buildChanged')
    const saved = await this.save(folder)
    if (tell) void this.tellEnded(folder, saved)
    // Unsaved, it stays held for the canvas to save.
    if (saved && showing === this.showing) this.show(undefined)
    return false
  }

  /** Shows the project already held in a new view. */
  private async reattach(folder: string) {
    this.setTitle(folder)
    this.connect(folder)
    await this.render(folder, ++this.showing)
  }

  /** Whether the backend has work for a folder that model.json doesn't. */
  private async holdsWork(folder: string): Promise<boolean> {
    if (folder !== this.folder) return false
    if (this.live) return true
    try {
      const graph = await this.graph(folder)
      // A backend just started has no project yet.
      return graph.dirty && !!graph.project_path
    } catch {
      return false
    }
  }

  dispose() {
    this.showing++
    clearTimeout(this.watching)
    this.bridge?.dispose()
  }

  private post(name: string, data: unknown) {
    this.view?.webview.postMessage({ kind: 'event', name, data })
  }

  private follow() {
    if (!this.view) return
    const front = this.editor.activeProject()
    const target = projectToShow(this.folder, this.live, this.unseen, front)
    if (target !== this.folder) this.show(target)
    else this.postOtherProject()
  }

  private postOtherProject() {
    const front = this.editor.activeProject()
    this.post('otherProject', { name: front && front !== this.folder ? path.basename(front) : null })
  }

  /** Points the view at a project (or none), holding its backend and
   * letting go of the last one's. */
  private show(folder: string | undefined) {
    const last = this.folder
    const lastHold = this.hold
    this.folder = folder
    this.unseen = false
    this.setBuild(false, false)
    this.bridge?.dispose()
    this.bridge = undefined
    const showing = ++this.showing
    if (folder) void this.open(folder, showing)
    if (last) void this.letGo(last, lastHold)
    if (!this.view) return
    this.setTitle(folder)
    if (!folder) {
      this.view.webview.options = { enableCommandUris: ['modelmaker.openProject', 'modelmaker.newProject'] }
      this.view.webview.html = emptyHtml()
    }
  }

  private setTitle(folder: string | undefined) {
    // Not its description: VS Code hides that when a container has one view.
    if (this.view) this.view.title = folder ? `Agent (${path.basename(folder)})` : 'Agent'
  }

  private connect(folder: string) {
    if (!this.view) return
    this.bridge = attachBridge(this.view.webview, folder, {
      onSaved: () => {},
      onPost: (name, data) => this.fromPage(folder, name, data),
    })
  }

  private async open(folder: string, showing: number) {
    const view = this.view
    const backend = this.backends.acquire(folder)
    this.hold = backend.then(
      () => true,
      () => false,
    )
    if (!view) return
    this.connect(folder)
    view.webview.html = loadingHtml(`Starting the Model-Maker backend for ${path.basename(folder)}…`)
    try {
      await backend
    } catch (e) {
      if (showing === this.showing) view.webview.html = loadingHtml(`Couldn't start Model-Maker: ${e instanceof Error ? e.message : e}`, true)
      return
    }
    await this.render(folder, showing)
  }

  private async render(folder: string, showing: number) {
    const view = this.view
    if (!view || showing !== this.showing) return
    const backend = await this.backends.acquire(folder).finally(() => this.backends.release(folder))
    // Restarted while this waited: the restart renders the new one.
    if (backend.stopped || showing !== this.showing) return
    const media = vscode.Uri.joinPath(this.context.extensionUri, 'media', 'webview')
    view.webview.options = {
      enableScripts: true,
      localResourceRoots: [media],
      portMapping: [{ webviewPort: backend.port, extensionHostPort: backend.port }],
    }
    const html = await webviewHtml(view.webview, media, backend, { view: 'agent' })
    if (!backend.stopped && showing === this.showing) view.webview.html = html
  }

  /** A new backend has no build; an open canvas loads the project into it. */
  private async restarted(folder: string) {
    this.unseen = false
    this.setBuild(false, false)
    if (this.editor.isOpen(folder)) await this.render(folder, ++this.showing)
    else this.follow()
  }

  private async letGo(folder: string, hold: Promise<boolean>) {
    if (!(await hold)) return
    await this.save(folder)
    this.backends.release(folder)
  }

  /** The canvas autosaves; with it closed, this saves what a build made.
   * Returns whether the project is saved. */
  private async save(folder: string): Promise<boolean> {
    try {
      if (!this.editor.isOpen(folder)) {
        const graph = await this.graph(folder)
        if (graph.dirty && graph.project_path) await (await this.backend(folder)).json('/project/save', { method: 'POST', body: {} })
      }
      return true
    } catch (e) {
      this.log.appendLine(`[${path.basename(folder)}] couldn't save after the build: ${e instanceof Error ? e.message : e}`)
      return false
    }
  }

  /** The backend of a folder that is held already. */
  private backend(folder: string) {
    return this.backends.acquire(folder).finally(() => this.backends.release(folder))
  }

  private async graph(folder: string) {
    return (await this.backend(folder)).json<{ dirty: boolean; project_path: string | null }>('/graph')
  }

  /** A build ended with its canvas closed. */
  private async tellEnded(folder: string, saved: boolean) {
    const name = path.basename(folder)
    if (saved) await this.offerCanvas(folder, `The AI build in ${name} has ended. Its work is saved in the project.`)
    else await this.offerCanvas(folder, `The AI build in ${name} has ended, but its work couldn't be saved. Open the canvas to save it.`)
  }

  private async offerCanvas(folder: string, message: string) {
    const choice = await vscode.window.showInformationMessage(message, 'Open Canvas')
    if (choice) await vscode.commands.executeCommand('vscode.openWith', vscode.Uri.file(path.join(folder, 'model.json')), VIEW_TYPE)
  }

  private setBuild(live: boolean, yourTurn: boolean) {
    this.live = live
    if (this.view) this.view.badge = live && yourTurn ? { value: 1, tooltip: 'The AI build is waiting for you' } : undefined
  }

  private async fromPage(folder: string, name: string, data: unknown) {
    if (folder !== this.folder) return
    switch (name) {
      case 'agentReady':
        this.post('selection', { ids: this.editor.selection(folder) })
        this.postOtherProject()
        return
      case 'buildState': {
        const { live, yourTurn } = data as { live: boolean; yourTurn: boolean }
        const ended = this.live && !live
        this.setBuild(live, yourTurn)
        this.editor.postToCanvas(folder, 'buildChanged')
        if (ended && !this.editor.isOpen(folder)) {
          this.unseen = true
          void this.save(folder).then((saved) => this.tellEnded(folder, saved))
        }
        this.follow()
        return
      }
      case 'openReport':
        if (!this.editor.postToCanvas(folder, 'openReport', data)) {
          void this.offerCanvas(folder, `The full report opens on ${path.basename(folder)}'s canvas.`)
          return
        }
        this.editor.revealCanvas(folder)
        return
      case 'switchProject': {
        // With its canvas open the build goes on there; without, this view
        // is all that keeps its backend.
        if (this.live && !this.editor.isOpen(folder)) {
          const choice = await vscode.window.showWarningMessage(
            `The canvas of ${path.basename(folder)} is closed, so its AI build stops if you switch. What's built so far is saved.`,
            { modal: true },
            'Switch and Stop',
          )
          if (choice !== 'Switch and Stop' || folder !== this.folder) return
        }
        this.show(this.editor.activeProject())
        return
      }
      default:
        this.log.appendLine(`[agent] unknown message: ${name}`)
    }
  }
}

function emptyHtml(): string {
  return `<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"></head>
<body style="font-family: var(--vscode-font-family); font-size: var(--vscode-font-size); color: var(--vscode-foreground); padding: 12px">
<p>The Model-Maker agent plans and builds a model on your canvas, and stops for your review along the way.</p>
<p>Open a project's canvas to start: <a href="command:modelmaker.openProject">open a project</a> or <a href="command:modelmaker.newProject">create one</a>.</p>
</body></html>`
}
