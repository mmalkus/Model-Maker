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
  const isCanvas = (t: vscode.Tab, key: string) => t.input instanceof vscode.TabInputCustom && t.input.viewType === VIEW_TYPE && t.input.uri.toString() === key
  const canvasOpen = (key: string) => vscode.window.tabGroups.all.some((g) => g.tabs.some((t) => isCanvas(t, key)))

  context.subscriptions.push(
    // "Reopen Editor With… > Text Editor" opens the text tab while the
    // canvas is still open in the same group, then closes the canvas.
    // Closing the canvas and opening the file again doesn't: that one goes
    // back to the canvas.
    vscode.window.tabGroups.onDidChangeTabs((e) => {
      for (const tab of e.opened) {
        if (!(tab.input instanceof vscode.TabInputText) || path.basename(tab.input.uri.path) !== PROJECT_FILE) continue
        const key = tab.input.uri.toString()
        if (tab.group.tabs.some((t) => isCanvas(t, key))) choseText.add(key)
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
    // Only files on disk in this window: not git:, diff or untitled views.
    if (uri.scheme !== 'file' && !vscode.workspace.getWorkspaceFolder(uri)) return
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
    const textTab = vscode.window.tabGroups.activeTabGroup.tabs.find((t) => t.input instanceof vscode.TabInputText && t.input.uri.toString() === key)
    try {
      // Never a preview tab: replacing a preview closes the canvas before
      // the text opens, and Reopen With would no longer look like one.
      await vscode.commands.executeCommand('vscode.openWith', uri, VIEW_TYPE, { viewColumn: editor.viewColumn, preview: false })
      if (textTab && !textTab.isDirty) await vscode.window.tabGroups.close(textTab, true)
    } catch (e) {
      log.appendLine(`Couldn't open ${uri.fsPath} in the canvas: ${e instanceof Error ? e.message : e}`)
    }
  }
}
