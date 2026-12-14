import assert from 'node:assert/strict'
import * as path from 'node:path'
import { test } from 'node:test'
import { AgentView, projectToShow } from '../../src/agent'
import { answers, EventEmitter } from '../stub/vscode'

// The Agent view follows the canvas in front, except while a build runs,
// and holds its project's backend for exactly as long as it shows it.

const A = path.resolve('/projects/a')
const B = path.resolve('/projects/b')
const settle = () => new Promise((r) => setTimeout(r, 5))

function setUp({ failing = [] as string[], saveFails = false } = {}) {
  const changed = new EventEmitter<void>()
  const restarted = new EventEmitter<string>()
  const open = new Set<string>()
  const toCanvas: string[] = []
  const toPage: Array<{ name: string; data: unknown }> = []
  const calls: string[] = []
  const refs = new Map<string, number>()
  let dirty = true
  let phase = 'building'
  let disposeView: () => void = () => {}
  let front: string | undefined
  let fromPage: (msg: unknown) => void = () => {}
  let port = 5000
  const editor = {
    onDidChangeCanvas: changed.event,
    activeProject: () => front,
    isOpen: (f: string) => open.has(f),
    selection: (f: string) => [`${path.basename(f)}1`],
    revealCanvas: () => {},
    postToCanvas: (f: string, name: string) => {
      if (open.has(f)) toCanvas.push(`${path.basename(f)}:${name}`)
      return open.has(f)
    },
  } as Record<string, unknown> & { holdsWork?: (f: string) => Promise<boolean> }
  const backends = {
    onDidRestart: restarted.event,
    acquire: async (f: string) => {
      if (failing.includes(f)) throw new Error('no python')
      refs.set(f, (refs.get(f) ?? 0) + 1)
      return {
        port: port++,
        token: 't',
        stopped: false,
        json: async (p: string) => {
          calls.push(`${path.basename(f)}:${p}`)
          if (p === '/agent/builds/current?cursor=1000000000') return { build: { phase } }
          if (p === '/project/save') {
            if (saveFails) throw new Error('disk full')
            dirty = false
          }
          return { dirty, project_path: f }
        },
      }
    },
    release: (f: string) => refs.set(f, (refs.get(f) ?? 0) - 1),
  }
  const view = {
    title: undefined as string | undefined,
    badge: undefined as unknown,
    onDidDispose: (fn: () => void) => {
      disposeView = fn
      return { dispose: () => {} }
    },
    webview: {
      html: '',
      options: {},
      cspSource: 'x:',
      asWebviewUri: (u: { fsPath: string }) => u.fsPath,
      onDidReceiveMessage: (fn: (msg: unknown) => void) => {
        fromPage = fn
        return { dispose: () => {} }
      },
      postMessage: (m: { name: string; data: unknown }) => toPage.push(m),
    },
  }
  const context = { subscriptions: [], extensionUri: { fsPath: '/ext' } }
  const agent = new AgentView(context as never, backends as never, editor as never, { appendLine: () => {} } as never, 20)
  return {
    view, toCanvas, toPage, calls, refs, editor, open,
    start: async (f?: string) => {
      if (f) open.add(f)
      front = f
      agent.resolveWebviewView(view as never)
      await settle()
    },
    /** Hides the view for good. */
    hide: async () => {
      disposeView()
      await settle()
    },
    /** The build gets on while no page is there to say so. */
    buildsOn: async (to: string) => {
      dirty = true
      phase = to
      await new Promise((r) => setTimeout(r, 60))
    },
    /** What VS Code does when the view goes to another side bar. */
    move: async () => {
      disposeView()
      await settle()
      view.title = undefined
      view.webview.html = ''
      agent.resolveWebviewView(view as never)
      await settle()
    },
    bringToFront: async (f: string) => {
      open.add(f)
      front = f
      changed.fire()
      await settle()
    },
    close: async (f: string, then?: string) => {
      open.delete(f)
      front = then
      changed.fire()
      await settle()
    },
    post: async (name: string, data?: unknown) => {
      fromPage({ kind: 'post', name, data })
      await settle()
    },
  }
}

const building = { live: true, yourTurn: false }
const over = { live: false, yourTurn: false }

test('a build that is not over keeps the view on its project', () => {
  assert.equal(projectToShow(A, true, false, B), A)
  assert.equal(projectToShow(A, false, false, B), B)
  assert.equal(projectToShow(A, false, false, undefined), undefined)
  assert.equal(projectToShow(undefined, true, false, B), B)
  // Ended with its canvas closed: shown until another canvas is in front.
  assert.equal(projectToShow(A, false, true, undefined), A)
  assert.equal(projectToShow(A, false, true, B), B)
})

test('the view follows the canvas in front and lets go of the last backend', async () => {
  const t = await setUp()
  await t.start()
  assert.match(t.view.webview.html, /command:modelmaker.openProject/)
  await t.bringToFront(A)
  assert.equal(t.view.title, 'Agent (a)')
  assert.match(t.view.webview.html, /"view":"agent"/)
  assert.equal(t.refs.get(A), 1)
  await t.bringToFront(B)
  assert.equal(t.view.title, 'Agent (b)')
  assert.deepEqual([t.refs.get(A), t.refs.get(B)], [0, 1])
  assert.deepEqual(t.calls, [], 'an open canvas saves for itself')
})

test('the page gets the selection, and the canvas hears about the build', async () => {
  const t = setUp()
  await t.start(A)
  await t.post('agentReady')
  assert.deepEqual(t.toPage.find((m) => m.name === 'selection')?.data, { ids: ['a1'] })
  ;(t.editor.onSelection as (f: string, ids: string[]) => void)(B, ['b9'])
  ;(t.editor.onSelection as (f: string, ids: string[]) => void)(A, ['a2'])
  assert.deepEqual(t.toPage.filter((m) => m.name === 'selection').at(-1)?.data, { ids: ['a2'] })
  await t.post('buildState', { live: true, yourTurn: true })
  assert.deepEqual(t.toCanvas, ['a:buildChanged'])
  assert.ok(t.view.badge)
  await t.post('buildState', building)
  assert.equal(t.view.badge, undefined)
})

test('a running build stays shown, and offers the project in front', async () => {
  const t = setUp()
  await t.start(A)
  await t.post('buildState', building)
  await t.bringToFront(B)
  assert.equal(t.view.title, 'Agent (a)')
  assert.deepEqual(t.toPage.at(-1), { kind: 'event', name: 'otherProject', data: { name: 'b' } })
  await t.post('switchProject')
  assert.equal(t.view.title, 'Agent (b)')
})

test("closing the canvas mid-build saves when the build ends, and keeps its result in view", async () => {
  const t = setUp()
  await t.start(A)
  await t.post('buildState', building)
  await t.close(A)
  assert.equal(t.refs.get(A), 1)
  assert.equal(await t.editor.holdsWork!(A), true, 'a reopened canvas must not reload the project')
  // Switching away would stop the build: asked, and declined.
  answers.push(undefined)
  await t.post('switchProject')
  assert.equal(t.refs.get(A), 1)
  await t.post('buildState', over)
  assert.deepEqual(t.calls, ['a:/graph', 'a:/project/save'])
  assert.equal(t.view.title, 'Agent (a)', 'the result is still there to read')
  assert.equal(t.refs.get(A), 1)
  assert.equal(await t.editor.holdsWork!(A), false)
  await t.bringToFront(B)
  assert.deepEqual([t.view.title, t.refs.get(A), t.refs.get(B)], ['Agent (b)', 0, 1])
})

test("a build that couldn't be saved isn't reloaded over when its canvas opens", async () => {
  const t = setUp({ saveFails: true })
  await t.start(A)
  await t.post('buildState', building)
  await t.close(A)
  await t.post('buildState', over)
  assert.ok(t.calls.includes('a:/project/save'))
  assert.equal(await t.editor.holdsWork!(A), true)
  assert.equal(await t.editor.holdsWork!(B), false)
  assert.equal(t.refs.get(A), 1)
})

test('moving the view keeps a build whose canvas is closed', async () => {
  const t = setUp()
  await t.start(A)
  await t.post('buildState', building)
  await t.close(A, B)
  await t.move()
  assert.equal(t.refs.get(A), 1, 'its backend is still held')
  assert.ok(t.calls.includes('a:/project/save'), 'saved in case the view never returns')
  assert.equal(t.view.title, 'Agent (a)')
  assert.match(t.view.webview.html, /"view":"agent"/)
  assert.equal(await t.editor.holdsWork!(A), true)
  // The new page is heard, and the backend let go of once.
  await t.post('buildState', building)
  await t.post('buildState', over)
  await t.bringToFront(B)
  assert.deepEqual([t.view.title, t.refs.get(A), t.refs.get(B)], ['Agent (b)', 0, 1])
})

test('a build with its view hidden is saved as it goes, and let go of once over', async () => {
  const t = setUp()
  await t.start(A)
  await t.post('buildState', building)
  await t.close(A)
  await t.hide()
  const saves = () => t.calls.filter((c) => c === 'a:/project/save').length
  assert.equal(saves(), 1)
  await t.buildsOn('building')
  assert.equal(saves(), 2, "saves what's new")
  assert.equal(t.refs.get(A), 1, 'the build goes on')
  await t.buildsOn('done')
  assert.equal(saves(), 3)
  assert.equal(t.refs.get(A), 0, 'nothing left to hold it for')
  const looked = t.calls.length
  await t.buildsOn('done')
  assert.equal(t.calls.length, looked, 'and it stops looking')
})

test("a hidden build that can't be saved stays held", async () => {
  const t = setUp({ saveFails: true })
  await t.start(A)
  await t.post('buildState', building)
  await t.close(A)
  await t.hide()
  await t.buildsOn('done')
  assert.equal(t.refs.get(A), 1)
  assert.equal(await t.editor.holdsWork!(A), true)
})

test('a view that comes back takes over from the watching', async () => {
  const t = setUp()
  await t.start(A)
  await t.post('buildState', building)
  await t.close(A)
  await t.move()
  const looked = t.calls.length
  await t.buildsOn('done')
  assert.equal(t.calls.length, looked, 'the page reports the build now')
  assert.deepEqual([t.view.title, t.refs.get(A)], ['Agent (a)', 1])
})

test('moving the view keeps a result not read yet, and an idle one follows the canvas', async () => {
  const t = setUp()
  await t.start(A)
  await t.post('buildState', building)
  await t.close(A)
  await t.post('buildState', over)
  await t.move()
  assert.deepEqual([t.view.title, t.refs.get(A)], ['Agent (a)', 1])
  await t.bringToFront(B)
  await t.move()
  assert.deepEqual([t.view.title, t.refs.get(A), t.refs.get(B)], ['Agent (b)', 0, 1])
})

test("a backend that didn't start isn't released", async () => {
  const t = setUp({ failing: [A] })
  await t.start(A)
  assert.match(t.view.webview.html, /no python/)
  await t.bringToFront(B)
  assert.equal(t.refs.get(A), undefined)
  assert.equal(t.refs.get(B), 1)
})
