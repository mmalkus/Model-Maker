import assert from 'node:assert/strict'
import { test } from 'node:test'
import { handOffPrompt, handOffTargets, setupCommandFor } from '../../src/handoff'

// With no LLM provider for the canvas, its AI buttons hand the request to
// the editor's chat assistant (see frontend/src/assistantHandoff.ts).
test('the prompt names the project, so the assistant picks the right canvas', () => {
  const text = handOffPrompt('  Fix block x.  ', '/work/pd')
  assert.ok(text.startsWith('Fix block x.\n\n'))
  assert.ok(text.includes('/work/pd'))
})

test('offers Copilot Chat and Claude Code only when they are there, and always the clipboard', () => {
  assert.deepEqual(handOffTargets(true, true), ['copilot', 'claude', 'copy'])
  assert.deepEqual(handOffTargets(true, false), ['copilot', 'copy'])
  assert.deepEqual(handOffTargets(false, true), ['claude', 'copy'])
  assert.deepEqual(handOffTargets(false, false), ['copy'])
})

test("offers the setup command for this editor's assistant", () => {
  assert.equal(setupCommandFor('vscode').command, 'modelmaker.setUpClaudeCode')
  assert.equal(setupCommandFor('cursor').command, 'modelmaker.setUpMcp')
  assert.match(setupCommandFor('windsurf').label, /Windsurf/)
})
