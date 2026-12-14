import assert from 'node:assert/strict'
import * as path from 'node:path'
import * as vscode from 'vscode'
import type { ExtensionApi } from '../../src/extension'

// Runs inside a real VS Code (npm test / CI's vscode job) on a workspace
// holding the demo project (`modelmaker-demo`), with modelmaker.pythonPath
// pointing at an interpreter that has the package installed.

const folder = () => path.join(vscode.workspace.workspaceFolders![0].uri.fsPath, 'projects', 'demo_pd_model')

async function activate(): Promise<ExtensionApi> {
  const ext = vscode.extensions.getExtension<ExtensionApi>('quantology.modelmaker')
  assert.ok(ext, 'extension not found')
  return ext.activate()
}

async function until<T>(fn: () => Promise<T | undefined>, timeoutMs: number, what: string): Promise<T> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    const value = await fn().catch(() => undefined)
    if (value !== undefined) return value
    await new Promise((r) => setTimeout(r, 500))
  }
  throw new Error(`timed out waiting for ${what}`)
}

suite('Model-Maker canvas', () => {
  test('opens the demo project on an authenticated backend, runs it green, and saves', async () => {
    const { backends } = await activate()
    const file = vscode.Uri.file(path.join(folder(), 'model.json'))
    await vscode.commands.executeCommand('vscode.openWith', file, 'modelmaker.model')

    // Shares the editor's backend (same folder).
    const backend = await backends.acquire(folder())
    try {
      assert.equal((await fetch(`${backend.apiBase}/api/health`)).status, 200)
      assert.equal((await fetch(`${backend.apiBase}/api/graph`)).status, 401, 'the API must require the token')

      // The editor loads the project once its backend is up.
      const graph = await until(
        async () => {
          const g = await backend.json<{ blocks: Record<string, { status: string }>; project_path: string | null }>('/graph')
          return g.project_path ? g : undefined
        },
        60_000,
        'the project to load',
      )
      assert.equal(path.resolve(graph.project_path!), path.resolve(folder()))
      assert.ok(Object.keys(graph.blocks).length > 0)

      await backend.json('/run_all', { method: 'POST' })
      const done = await until(
        async () => {
          const g = await backend.json<{ blocks: Record<string, { status: string }>; sweep_running: boolean }>('/graph')
          const statuses = Object.values(g.blocks).map((b) => b.status)
          return !g.sweep_running && !statuses.includes('running') ? statuses : undefined
        },
        300_000,
        'the run to finish',
      )
      assert.deepEqual([...new Set(done)], ['green'])

      const before = (await vscode.workspace.fs.stat(file)).mtime
      await new Promise((r) => setTimeout(r, 1100))
      await backend.json('/project/save', { method: 'POST', body: {} })
      assert.ok((await vscode.workspace.fs.stat(file)).mtime > before, 'save should rewrite model.json')
    } finally {
      backends.release(folder())
    }
  })

  test('the chat tools are registered and read the open canvas', async () => {
    await activate()
    const names = vscode.lm.tools.filter((t) => t.name.startsWith('modelmaker_')).map((t) => t.name)
    assert.ok(names.includes('modelmaker_get_graph') && names.includes('modelmaker_run'), names.join(', '))
    // Read-only, so no confirmation is asked.
    const result = await vscode.lm.invokeTool('modelmaker_get_graph', { input: {}, toolInvocationToken: undefined })
    const text = result.content.map((p) => (p instanceof vscode.LanguageModelTextPart ? p.value : '')).join('')
    assert.ok(JSON.parse(text).blocks.length > 0)
  })

  test('the Copilot relay is offered to the backend', async () => {
    const { backends } = await activate()
    const backend = await backends.acquire(folder())
    try {
      const settings = await backend.json<{ providers: string[]; settings: Record<string, { available?: boolean }> }>('/llm/settings')
      assert.ok(settings.providers.includes('copilot'))
      assert.equal(settings.settings.copilot.available, true)
    } finally {
      backends.release(folder())
    }
  })

  test('the block library opens in a tab of its own, once per project', async () => {
    await activate()
    const file = vscode.Uri.file(path.join(folder(), 'model.json'))
    await vscode.commands.executeCommand('vscode.openWith', file, 'modelmaker.model')
    const libraryTabs = () =>
      vscode.window.tabGroups.all.flatMap((g) => g.tabs).filter((t) => t.input instanceof vscode.TabInputWebview && t.label.startsWith('Block Library'))
    await vscode.commands.executeCommand('modelmaker.openLibrary')
    await until(async () => (libraryTabs().length === 1 ? true : undefined), 30_000, 'the library tab')
    assert.equal(libraryTabs()[0].label, 'Block Library: demo_pd_model')
    // Asking again brings the same tab to the front.
    await vscode.commands.executeCommand('vscode.openWith', file, 'modelmaker.model')
    await vscode.commands.executeCommand('modelmaker.openLibrary')
    assert.equal(libraryTabs().length, 1)
  })

  test('the Agent view opens from its command', async () => {
    await activate()
    const file = vscode.Uri.file(path.join(folder(), 'model.json'))
    await vscode.commands.executeCommand('vscode.openWith', file, 'modelmaker.model')
    await vscode.commands.executeCommand('modelmaker.openAgent')
  })

  test("a project's model.json opened as text moves to the canvas; other model.json files stay text", async () => {
    await activate()
    await vscode.commands.executeCommand('workbench.action.closeAllEditors')
    const file = vscode.Uri.file(path.join(folder(), 'model.json'))
    const tabsFor = (uri: vscode.Uri) => vscode.window.tabGroups.all.flatMap((g) => g.tabs).filter((t) => (t.input as { uri?: vscode.Uri })?.uri?.toString() === uri.toString())
    const isCanvas = (t: vscode.Tab) => t.input instanceof vscode.TabInputCustom && t.input.viewType === 'modelmaker.model'

    await vscode.window.showTextDocument(file)
    await until(async () => {
      const tabs = tabsFor(file)
      return tabs.length === 1 && isCanvas(tabs[0]) ? true : undefined
    }, 30_000, 'the text editor to be replaced by the canvas')

    // Closed, then opened again straight away: the canvas again.
    await vscode.commands.executeCommand('workbench.action.closeAllEditors')
    await vscode.window.showTextDocument(file)
    await until(async () => {
      const tabs = tabsFor(file)
      return tabs.length === 1 && isCanvas(tabs[0]) ? true : undefined
    }, 30_000, 'the canvas, on opening the file again')

    // "Reopen Editor With > Text Editor": the JSON stays, now and on later opens.
    await vscode.commands.executeCommand('workbench.action.reopenTextEditor')
    await new Promise((r) => setTimeout(r, 3000))
    assert.ok(tabsFor(file).length === 1 && tabsFor(file)[0].input instanceof vscode.TabInputText, 'Reopen With > Text Editor should stay text')
    await vscode.commands.executeCommand('workbench.action.closeAllEditors')
    await vscode.window.showTextDocument(file)
    await new Promise((r) => setTimeout(r, 3000))
    assert.ok(tabsFor(file).every((t) => t.input instanceof vscode.TabInputText), 'text chosen this session should stay text')

    // Opening the canvas again undoes that choice.
    await vscode.commands.executeCommand('workbench.action.closeAllEditors')
    await vscode.commands.executeCommand('vscode.openWith', file, 'modelmaker.model')
    await vscode.commands.executeCommand('workbench.action.closeAllEditors')
    await vscode.window.showTextDocument(file)
    await until(async () => (tabsFor(file).some(isCanvas) ? true : undefined), 30_000, 'the canvas, after it was opened again')

    // Text opened beside the open canvas (a search hit, say) isn't a choice.
    await vscode.window.showTextDocument(file, { selection: new vscode.Range(3, 0, 3, 0) })
    await new Promise((r) => setTimeout(r, 1000))
    await vscode.commands.executeCommand('workbench.action.closeAllEditors')
    // At the top: VS Code may restore the cursor on line 4, which counts as
    // opening at a location (and keeps it text) -- not what this checks.
    await vscode.window.showTextDocument(file, { selection: new vscode.Range(0, 0, 0, 0) })
    await until(async () => (tabsFor(file).some(isCanvas) ? true : undefined), 30_000, 'the canvas, after text was opened beside it')

    // A diff of the project stays a diff.
    await vscode.commands.executeCommand('workbench.action.closeAllEditors')
    const before = vscode.Uri.file(path.join(vscode.workspace.workspaceFolders![0].uri.fsPath, 'diff-left', 'model.json'))
    await vscode.workspace.fs.copy(file, before, { overwrite: true })
    try {
      await vscode.commands.executeCommand('vscode.diff', before, file, 'model.json changes')
      await new Promise((r) => setTimeout(r, 3000))
      const all = vscode.window.tabGroups.all.flatMap((g) => g.tabs)
      assert.ok(!all.some(isCanvas), 'a diff should not open the canvas')
      assert.ok(all.some((t) => t.input instanceof vscode.TabInputTextDiff), 'the diff should stay open')
    } finally {
      await vscode.commands.executeCommand('workbench.action.closeAllEditors')
      await vscode.workspace.fs.delete(vscode.Uri.joinPath(before, '..'), { recursive: true })
    }

    const other = vscode.Uri.file(path.join(vscode.workspace.workspaceFolders![0].uri.fsPath, 'unrelated', 'model.json'))
    await vscode.workspace.fs.writeFile(other, Buffer.from('{"layers": [64, 32]}\n'))
    try {
      await vscode.window.showTextDocument(other)
      await new Promise((r) => setTimeout(r, 3000))
      assert.ok(tabsFor(other).length === 1 && tabsFor(other)[0].input instanceof vscode.TabInputText)
    } finally {
      await vscode.commands.executeCommand('workbench.action.closeAllEditors')
      await vscode.workspace.fs.delete(vscode.Uri.joinPath(other, '..'), { recursive: true })
    }
  })
})
