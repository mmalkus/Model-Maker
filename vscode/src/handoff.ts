import * as vscode from 'vscode'
import { editorKind, MCP_CLIENTS, type McpClient } from './mcpConfig'

// The canvas's AI buttons (Create / Edit / Fix with AI, Draft, Suggest fix)
// call an LLM provider from the backend. When none is set up -- no Copilot,
// no API key, no claude CLI -- the canvas hands the request to the editor's
// chat assistant instead (frontend/src/assistantHandoff.ts builds the
// prompt). The assistant has the Model-Maker tools (the vscode.lm tools for
// Copilot, modelmaker-mcp for Claude Code, Cursor and Windsurf) and its own
// model, so no key is needed anywhere.

// The commands the Claude Code extension opens its chat with, newest first.
// Only offered when one is actually registered.
const CLAUDE_CODE_OPEN_COMMANDS = ['claude-vscode.sidebar.open', 'claude-vscode.editor.open']

export type HandOffTarget = 'copilot' | 'copy'

/** The prompt as sent: the canvas's request plus which project it's about,
 * so an assistant with several canvases open picks the right one. */
export function handOffPrompt(prompt: string, projectFolder: string): string {
  return `${prompt.trim()}\n\nThe Model-Maker project is ${projectFolder}; its canvas is open in the editor. Use the Model-Maker tools.`
}

/** Where a request can go: Copilot Chat when it's there to take it, and
 * always the clipboard, for Claude Code, Cursor, Windsurf or anything else
 * with the Model-Maker MCP server. */
export function handOffTargets(copilotChat: boolean): HandOffTarget[] {
  return copilotChat ? ['copilot', 'copy'] : ['copy']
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

export async function askAssistant(prompt: string, projectFolder: string): Promise<void> {
  const text = handOffPrompt(prompt, projectFolder)
  const commands = await vscode.commands.getCommands(true)
  const targets = handOffTargets(await copilotChatAvailable(commands))

  let target: HandOffTarget | undefined = targets[0]
  if (targets.length > 1) {
    const items = [
      { label: '$(copilot) Copilot Chat', description: 'agent mode, with the Model-Maker tools', target: 'copilot' as const },
      { label: '$(clippy) Copy the request', description: 'to paste into Claude Code or another assistant', target: 'copy' as const },
    ]
    target = (await vscode.window.showQuickPick(items, { title: 'Ask which assistant?' }))?.target
  }
  if (target === 'copilot') {
    // Opens the chat with the request filled in, in agent mode, so it can
    // use the tools. Every edit it makes still asks first.
    await vscode.commands.executeCommand('workbench.action.chat.open', { query: text, mode: 'agent' })
  } else if (target === 'copy') {
    await copyForAssistant(text, commands)
  }
}

async function copyForAssistant(text: string, commands: string[]) {
  await vscode.env.clipboard.writeText(text)
  const editor = editorKind(vscode.env.appName)
  const claudeOpen = editor === 'vscode' ? CLAUDE_CODE_OPEN_COMMANDS.find((c) => commands.includes(c)) : undefined
  const setup = setupCommandFor(editor)
  const actions = [...(claudeOpen ? ['Open Claude Code'] : []), setup.label]
  const choice = await vscode.window.showInformationMessage(
    "Request copied. Paste it into your assistant's chat (Claude Code, Cursor, Windsurf, ...): it does this with the Model-Maker tools. " +
      `First time? ${setup.label} gives it those tools.`,
    ...actions,
  )
  if (choice === 'Open Claude Code' && claudeOpen) await vscode.commands.executeCommand(claudeOpen)
  else if (choice === setup.label) await vscode.commands.executeCommand(setup.command)
}
