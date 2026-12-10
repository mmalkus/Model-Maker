import assert from 'node:assert/strict'
import { test } from 'node:test'
import { associated, isProjectJson, type OpenFacts, shouldOpenInCanvas } from '../../src/autoOpen'

const project: OpenFacts = {
  enabled: true,
  fileName: 'model.json',
  text: '{\n  "artifacts": {},\n  "blocks": {},\n  "modelmaker_version": 2\n}\n',
  dirty: false,
  associations: {},
  atStart: true,
  canvasOpen: false,
  choseText: false,
}

test("a Model-Maker project's model.json opens in the canvas", () => {
  assert.equal(shouldOpenInCanvas(project), true)
})

test('an unrelated model.json stays text', () => {
  assert.equal(shouldOpenInCanvas({ ...project, text: '{"layers": [64, 32]}' }), false)
  assert.equal(shouldOpenInCanvas({ ...project, fileName: 'other.json' }), false)
})

test('the user wanting text wins', () => {
  assert.equal(shouldOpenInCanvas({ ...project, enabled: false }), false)
  assert.equal(shouldOpenInCanvas({ ...project, choseText: true }), false)
  assert.equal(shouldOpenInCanvas({ ...project, associations: { '*.json': 'default' } }), false)
  // Opened to a search hit or a definition, not plainly.
  assert.equal(shouldOpenInCanvas({ ...project, atStart: false }), false)
})

test('no move with unsaved edits or the canvas already open', () => {
  assert.equal(shouldOpenInCanvas({ ...project, dirty: true }), false)
  assert.equal(shouldOpenInCanvas({ ...project, canvasOpen: true }), false)
})

test('editor associations match on the file name', () => {
  assert.equal(associated({ 'model.json': 'default' }, 'model.json'), true)
  assert.equal(associated({ '**/model.json': 'default' }, 'model.json'), true)
  assert.equal(associated({ '*.json': 'default' }, 'model.json'), true)
  assert.equal(associated({ 'model.*': 'default' }, 'model.json'), true)
  assert.equal(associated({ '*.csv': 'default' }, 'model.json'), false)
  assert.equal(associated({ 'models.json': 'default' }, 'model.json'), false)
  assert.equal(associated({}, 'model.json'), false)
})

test('the project marker is a top-level key, wherever it sorts', () => {
  // Written with sort_keys: past several KB of blocks in a real project.
  const big = JSON.stringify({ blocks: { b: { code: 'x'.repeat(20_000) } }, modelmaker_version: 2 }, null, 2)
  assert.equal(isProjectJson(big), true)
  assert.equal(isProjectJson('{"config": {"modelmaker_version": 2}}'), false)
  assert.equal(isProjectJson('[1, 2]'), false)
  // Half-written: fall back to the key appearing at all.
  assert.equal(isProjectJson('{"modelmaker_version": 2, "blocks": {'), true)
  assert.equal(isProjectJson('{"layers": ['), false)
})
