import * as path from 'node:path'
import * as vscode from 'vscode'
import { VIEW_TYPE } from './editor'

// The canvas is only an "option" editor for model.json (§5.1 of the plan:
// plenty of unrelated repos have a model.json). This makes it the editor
// for the ones Model-Maker wrote: when one of those opens as text, it is
// reopened in the canvas instead. Other model.json files stay text.

export const PROJECT_FILE = 'model.json'
// A top-level key of every model.json Model-Maker writes
// (modelmaker/project.py), and how this tells one apart from unrelated
// files of the same name. Keys are written sorted, so it isn't near the top.
export const FORMAT_KEY = 'modelmaker_version'

/** Whether this text is a Model-Maker project file. */
export function isProjectJson(text: string): boolean {
  try {
    const data: unknown = JSON.parse(text)
    return typeof data === 'object' && data !== null && !Array.isArray(data) && FORMAT_KEY in data
  } catch {
    // Mid-edit or hand-broken: the key anywhere still says whose it is.
    return text.includes(`"${FORMAT_KEY}"`)
  }
}
const SETTING = 'openProjectsInCanvas'
// Reopen With closes the canvas about 10 ms after the text tab opens;
// a person closing it after opening the JSON beside it takes far longer.
const REOPEN_WITH_MS = 300
const CANVAS_TAB_TIMEOUT_MS = 10_000

/** What decides whether a text editor on a model.json moves to the canvas. */
export type OpenFacts = {
  enabled: boolean
  fileName: string
  text: string
  dirty: boolean
  /** workbench.editorAssociations: the user's own choice for this file wins. */
  associations: Record<string, string>
  /** Cursor at the very start: opened plainly, not to a search hit or a definition. */
  atStart: boolean
  canvasOpen: boolean
  /** The user switched its canvas to text this session (Reopen Editor With). */
  choseText: boolean
}

export function shouldOpenInCanvas(f: OpenFacts): boolean {
  if (!f.enabled || f.fileName !== PROJECT_FILE) return false
  if (f.dirty || !f.atStart || f.canvasOpen || f.choseText) return false
  if (associated(f.associations, f.fileName)) return false
  return isProjectJson(f.text)
}

/** Whether a workbench.editorAssociations key covers this file name. Keys
 * are globs ("*.json", "**\/model.json", "model.json"); a pattern with a
 * folder in it is matched on its last segment, which errs on the side of
 * leaving the user's file alone. */
export function associated(associations: Record<string, string>, fileName: string): boolean {
  return Object.keys(associations ?? {}).some((key) => {
    const last = key.split(/[\\/]/).pop() ?? ''
    const re = new RegExp(`^${last.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*+/g, '[^/]*').replace(/\?/g, '.')}$`, 'i')
    return re.test(fileName)
  })
}

export function registerAutoOpen(context: vscode.ExtensionContext, log: vscode.OutputChannel) {
  const choseText = new Set<string>()
  // Text tabs that opened beside their file's canvas, until the canvas closes.
  const besideCanvas = new Map<string, { group: vscode.TabGroup; at: number }>()
  const isCanvas = (t: vscode.Tab, key: string) => t.input instanceof vscode.TabInputCustom && t.input.viewType === VIEW_TYPE && t.input.uri.toString() === key
  const canvasOpen = (key: string) => vscode.window.tabGroups.all.some((g) => g.tabs.some((t) => isCanvas(t, key)))
  const projectText = (t: vscode.Tab) => t.input instanceof vscode.TabInputText && path.basename(t.input.uri.path) === PROJECT_FILE

  context.subscriptions.push(
    // "Reopen Editor With… > Text Editor" opens the text tab while the
    // canvas is still open in the same group, then closes the canvas at
    // once. A search hit or a definition opened beside the canvas leaves it
    // open, and closing the canvas, then opening the file, goes back to the
    // canvas. Opening the canvas again undoes the choice.
    vscode.window.tabGroups.onDidChangeTabs((e) => {
      for (const tab of e.opened) {
        if (tab.input instanceof vscode.TabInputCustom && tab.input.viewType === VIEW_TYPE) {
          choseText.delete(tab.input.uri.toString())
        } else if (projectText(tab)) {
          const key = (tab.input as vscode.TabInputText).uri.toString()
          if (tab.group.tabs.some((t) => isCanvas(t, key))) besideCanvas.set(key, { group: tab.group, at: Date.now() })
        }
      }
      for (const tab of e.closed) {
        if (!(tab.input instanceof vscode.TabInputCustom) || tab.input.viewType !== VIEW_TYPE) continue
        const key = tab.input.uri.toString()
        const beside = besideCanvas.get(key)
        besideCanvas.delete(key)
        // Reopen With leaves the text tab open; Close All closes it first.
        const textStays = tab.group.tabs.some((t) => t.input instanceof vscode.TabInputText && t.input.uri.toString() === key)
        if (beside && beside.group.viewColumn === tab.group.viewColumn && textStays && Date.now() - beside.at < REOPEN_WITH_MS) choseText.add(key)
      }
    }),
    vscode.window.onDidChangeActiveTextEditor((editor) => {
      if (!editor || path.basename(editor.document.uri.path) !== PROJECT_FILE) return
      // Let a "Reopen Editor With" finish closing the canvas first.
      setTimeout(() => void consider(editor), 0)
    }),
  )

  async function consider(editor: vscode.TextEditor) {
    const doc = editor.document
    const uri = doc.uri
    const key = uri.toString()
    // A file on disk, or one in a workspace folder (a remote's files):
    // not git: or untitled documents.
    if (uri.scheme !== 'file' && !vscode.workspace.getWorkspaceFolder(uri)) return
    // Only a plain text editor in front: not a side of a diff or a merge
    // editor, which are text editors on the same file too.
    const textTab = vscode.window.tabGroups.activeTabGroup.activeTab
    if (!(textTab?.input instanceof vscode.TabInputText) || textTab.input.uri.toString() !== key) return
    const sel = editor.selection
    const facts: OpenFacts = {
      enabled: vscode.workspace.getConfiguration('modelmaker', uri).get<boolean>(SETTING, true),
      fileName: path.basename(uri.path),
      text: doc.getText(),
      dirty: doc.isDirty,
      associations: vscode.workspace.getConfiguration('workbench').get<Record<string, string>>('editorAssociations', {}),
      atStart: sel.isEmpty && sel.active.line === 0 && sel.active.character === 0,
      canvasOpen: canvasOpen(key),
      choseText: choseText.has(key),
    }
    if (!shouldOpenInCanvas(facts)) return
    // Still the one in front? The user may have moved on.
    if (vscode.window.activeTextEditor?.document.uri.toString() !== key) return
    // Never a preview tab: replacing a preview closes the canvas before
    // the text opens, and Reopen With would no longer look like one. The
    // command returns only once the backend is up (seconds), so the text tab
    // goes as soon as the canvas tab is there.
    const column = textTab.group.viewColumn
    const canvasShown = waitForTab((t) => t.group.viewColumn === column && isCanvas(t, key), CANVAS_TAB_TIMEOUT_MS)
    const opened = Promise.resolve(vscode.commands.executeCommand('vscode.openWith', uri, VIEW_TYPE, { viewColumn: editor.viewColumn, preview: false }))
    opened.catch((e) => log.appendLine(`Couldn't open ${uri.fsPath} in the canvas: ${e instanceof Error ? e.message : e}`))
    if (!(await canvasShown)) return
    const group = vscode.window.tabGroups.all.find((g) => g.viewColumn === column)
    const text = group?.tabs.find((t) => t.input instanceof vscode.TabInputText && t.input.uri.toString() === key)
    if (text && !text.isDirty) await vscode.window.tabGroups.close(text, true)
  }
}

/** Resolves true once a tab matching `match` is open, false after `ms`. */
function waitForTab(match: (t: vscode.Tab) => boolean, ms: number): Promise<boolean> {
  const present = () => vscode.window.tabGroups.all.some((g) => g.tabs.some(match))
  if (present()) return Promise.resolve(true)
  return new Promise((resolve) => {
    const done = (found: boolean) => {
      clearTimeout(timer)
      sub.dispose()
      resolve(found)
    }
    const sub = vscode.window.tabGroups.onDidChangeTabs(() => present() && done(true))
    const timer = setTimeout(() => done(false), ms)
  })
}
