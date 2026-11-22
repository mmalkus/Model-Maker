// When the canvas has no LLM provider it can call (VS Code without Copilot,
// no API key, no claude CLI), its AI buttons hand the request to the
// editor's chat assistant instead: Copilot Chat, Claude Code, Cursor or
// Windsurf, which already have the Model-Maker tools (modelmaker-mcp, or
// the extension's language-model tools) and their own model. These build
// the prompt; host.askAssistant delivers it (vscode/src/handoff.ts).

import { host } from './host'
import type { BlockOut, LLMSettingsOut } from './types'

/** Whether AI buttons should hand off to the assistant: only where there is
 * one to hand off to (VS Code), and only when the active provider can't
 * take the call itself. */
export function handOffActive(settings: LLMSettingsOut | null | undefined): boolean {
  return !!host.askAssistant && !!settings?.active_problem
}

export function askAssistant(prompt: string) {
  host.askAssistant?.(prompt).catch((e) => host.notify((e as Error).message))
}

const MAX_ERROR_CHARS = 1500

function clip(text: string): string {
  return text.length > MAX_ERROR_CHARS ? `${text.slice(0, MAX_ERROR_CHARS)} …` : text
}

// The user's own words as a sentence, so the next one doesn't run on.
function sentence(text: string): string {
  const t = text.trim()
  return /[.!?:]$/.test(t) ? t : `${t}.`
}

function blockRef(block: Pick<BlockOut, 'id' | 'name'>): string {
  return `"${block.name}" (block id ${block.id})`
}

const BLOCK_RULES =
  "Read Model-Maker's block guide first (the get_block_guide tool), then write the file, and validate it with " +
  'check_block_file until it passes.'

/** Create with AI: a new library block. */
export function createBlockPrompt(opts: {
  instruction: string
  file?: string
  contextBlock?: BlockOut
  addToCanvas: boolean
}): string {
  const parts = [`Create a new block in my Model-Maker block library: ${sentence(opts.instruction)}`]
  parts.push(opts.file ? `Add it to the library file ${opts.file}, reusing its helpers.` : 'Put it in a new library file.')
  if (opts.contextBlock)
    parts.push(`Its input is the output of ${blockRef(opts.contextBlock)} on the canvas: look at its columns before writing the code.`)
  parts.push(BLOCK_RULES)
  if (opts.addToCanvas)
    parts.push(
      opts.contextBlock
        ? `Then place it on the canvas, wire it after ${blockRef(opts.contextBlock)} and run it.`
        : 'Then place it on the canvas.',
    )
  return parts.join(' ')
}

/** Edit with AI: change an existing library block. */
export function editBlockPrompt(opts: { instruction: string; file: string; block: string }): string {
  return [
    `Change the block ${opts.block} in my Model-Maker library file ${opts.file}: ${sentence(opts.instruction)}`,
    BLOCK_RULES,
    'If copies of it are placed on the canvas, preview the update with update_block and ask me before applying it.',
  ].join(' ')
}

/** Fix with AI on a red library block: fix the library file, then update
 * the placed copy and run it. */
export function fixLibraryBlockPrompt(opts: { block: BlockOut; file?: string | null; instruction?: string }): string {
  const parts = [
    `The block ${blockRef(opts.block)} on the Model-Maker canvas fails with this error:\n\n${clip(opts.block.last_error ?? '(no error recorded)')}\n`,
  ]
  if (opts.instruction?.trim()) parts.push(`Note: ${sentence(opts.instruction)}`)
  parts.push(
    opts.file
      ? `Its code is the library file ${opts.file}. Fix it there.`
      : 'Its code comes from my block library. Find its file and fix it there.',
  )
  parts.push(BLOCK_RULES)
  parts.push('Then move the placed block to the fixed version with update_block and run it again.')
  return parts.join(' ')
}

/** The inspector's Draft: choose a block's params from a description. */
export function draftParamsPrompt(block: BlockOut, instruction: string): string {
  return [
    `On the Model-Maker canvas, set the params of ${blockRef(block)}, a ${block.category} block: ${sentence(instruction)}`,
    'Look at the columns it receives first. Only change its params, not its code.',
  ].join(' ')
}

/** The inspector's Suggest fix: fix a red block through its params. */
export function fixParamsPrompt(block: BlockOut): string {
  return [
    `The block ${blockRef(block)} on the Model-Maker canvas fails with this error:\n\n${clip(block.last_error ?? '(no error recorded)')}\n`,
    'Fix it by changing its params (look at the columns it receives first), then run it again.',
    "If the params can't fix it, tell me what's wrong instead of changing the code.",
  ].join(' ')
}
