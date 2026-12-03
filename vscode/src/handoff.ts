import * as vscode from 'vscode'
import { editorKind, MCP_CLIENTS, type McpClient } from './mcpConfig'

// The canvas's AI buttons (Create / Edit / Fix with AI, Draft, Suggest fix)
// call an LLM provider from the backend. When none is set up -- no Copilot,
// no API key, no claude CLI -- the canvas hands the request to the editor's
// chat assistant instead (frontend/src/assistantHandoff.ts builds the
// prompt). The assistant has the Model-Maker tools (the vscode.lm tools for
// Copilot, modelmaker-mcp for Claude Code, Cursor and Windsurf) and its own
// model, so no key is needed anywhere.

// Claude Code's "Open in New Tab" command (anthropic.claude-code
// package.json). It takes (sessionId, initialPrompt) and puts the prompt in
// the chat's input box without sending it; with the extension set to open in
// the sidebar it opens there instead. Those arguments aren't documented, so
// the request is also on the clipboard in case a later version ignores them.
export const CLAUDE_CODE_OPEN_COMMAND = 'claude-vscode.editor.open'

export type HandOffTarget = 'copilot' | 'claude' | 'copy'

/** The prompt as sent: the canvas's request plus which project it's about,
 * so an assistant with several canvases open picks the right one. */
export function handOffPrompt(prompt: string, projectFolder: string): string {
  return `${prompt.trim()}\n\nThe Model-Maker project is ${projectFolder}; its canvas is open in the editor. Use the Model-Maker tools.`
}

/** Where a request can go: Copilot Chat and Claude Code when they're there
 * to take it, and always the clipboard, for Cursor, Windsurf or anything
 * else with the Model-Maker MCP server. */
export function handOffTargets(copilotChat: boolean, claudeCode: boolean): HandOffTarget[] {
  return [...(copilotChat ? ['copilot' as const] : []), ...(claudeCode ? ['claude' as const] : []), 'copy']
}

/** The setup command to offer after copying, for this editor's assistant. */
export function setupCommandFor(editor: McpClient | 'vscode'): { label: string; command: string } {
  return editor === 'vscode'
    ? { label: 'Set Up Claude Code', command: 'modelmaker.setUpClaudeCode' }
    : { label: `Set Up ${MCP_CLIENTS[editor].name} Agent Tools`, command: 'modelmaker.setUpMcp' }
}

async function copilotChatAvailable(commands: string[]): Promise<boolean> {
  if (!commands.includes('workbench.action.chat.open')) return false
  try {
    return (await vscode.lm.selectChatModels({ vendor: 'copilot' })).length > 0
  } catch {
    return false
  }
}

const TARGET_ITEMS = [
  { label: '$(copilot) Copilot Chat', description: 'agent mode, with the Model-Maker tools', target: 'copilot' as const },
  { label: 'Claude Code', description: 'opens a new chat with the request filled in', target: 'claude' as const },
  { label: '$(clippy) Copy the request', description: 'to paste into another assistant', target: 'copy' as const },
]

export async function askAssistant(prompt: string, projectFolder: string): Promise<void> {
  const text = handOffPrompt(prompt, projectFolder)
  const commands = await vscode.commands.getCommands(true)
  const editor = editorKind(vscode.env.appName)
  const claudeCode = editor === 'vscode' && commands.includes(CLAUDE_CODE_OPEN_COMMAND)
  const targets = handOffTargets(await copilotChatAvailable(commands), claudeCode)

  let target: HandOffTarget | undefined = targets[0]
  if (targets.length > 1) {
    const items = TARGET_ITEMS.filter((i) => targets.includes(i.target))
    target = (await vscode.window.showQuickPick(items, { title: 'Ask which assistant?' }))?.target
  }
  if (target === 'copilot') {
    // Opens the chat in agent mode, so it can use the tools, and sends the
    // request. Every edit it makes still asks first. Also copied, in case a
    // VS Code version opens it in ask mode, without the tools.
    await vscode.env.clipboard.writeText(text)
    await vscode.commands.executeCommand('workbench.action.chat.open', { query: text, mode: 'agent' })
  } else if (target === 'claude') {
    await vscode.env.clipboard.writeText(text)
    await vscode.commands.executeCommand(CLAUDE_CODE_OPEN_COMMAND, undefined, text)
    const setup = setupCommandFor('vscode')
    const choice = await vscode.window.showInformationMessage(
      'The request is in a new Claude Code chat (and on the clipboard): review it and press Enter. ' +
        `First time? ${setup.label} gives it the Model-Maker tools.`,
      setup.label,
    )
    if (choice === setup.label) await vscode.commands.executeCommand(setup.command)
  } else if (target === 'copy') {
    await copyForAssistant(text, editor)
  }
}

async function copyForAssistant(text: string, editor: McpClient | 'vscode') {
  await vscode.env.clipboard.writeText(text)
  const setup = setupCommandFor(editor)
  const choice = await vscode.window.showInformationMessage(
    "Request copied. Paste it into your assistant's chat (Claude Code, Cursor, Windsurf, ...): it does this with the Model-Maker tools. " +
      `First time? ${setup.label} gives it those tools.`,
    setup.label,
  )
  if (choice === setup.label) await vscode.commands.executeCommand(setup.command)
}
