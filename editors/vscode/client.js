'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');

let client = null;

function resolveTautExecutable(vscode) {
  const cfg = vscode.workspace.getConfiguration('taut');
  const configured = (cfg.get('executable') || 'taut').trim();
  if (configured !== 'taut' && configured !== '') {
    return configured;
  }

  const folders = vscode.workspace.workspaceFolders || [];
  for (const folder of folders) {
    const root = folder.uri.fsPath;
    for (const rel of ['target/release/taut', 'target/debug/taut']) {
      const candidate = path.join(root, rel);
      if (fs.existsSync(candidate)) {
        return candidate;
      }
    }
  }

  const home = os.homedir();
  for (const candidate of [
    path.join(home, '.local', 'bin', 'taut'),
    path.join(home, '.cargo', 'bin', 'taut'),
    '/opt/homebrew/bin/taut',
    '/usr/local/bin/taut',
  ]) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }

  return 'taut';
}

async function startClient(vscode, outputChannel) {
  const { LanguageClient } = require('vscode-languageclient/node');
  const command = resolveTautExecutable(vscode);
  outputChannel.appendLine(`[taut] Starting language server: ${command} lsp`);

  const serverOptions = {
    run: { command, args: ['lsp'] },
    debug: { command, args: ['lsp'] },
  };

  const watcher = vscode.workspace.createFileSystemWatcher('**/*.{tn,toml}');
  const clientOptions = {
    documentSelector: [{ scheme: 'file', language: 'taut' }],
    outputChannel,
    synchronize: {
      configurationSection: 'taut',
      fileEvents: watcher,
    },
  };

  client = new LanguageClient(
    'tautLanguageServer',
    'Taut Language Server',
    serverOptions,
    clientOptions
  );

  await client.start();
  return watcher;
}

async function activate(context) {
  const vscode = require('vscode');
  const outputChannel = vscode.window.createOutputChannel('Taut Language Server');
  context.subscriptions.push(outputChannel);

  const watcher = await startClient(vscode, outputChannel);
  context.subscriptions.push(watcher);

  const restartCmd = vscode.commands.registerCommand('taut.restartServer', async () => {
    outputChannel.appendLine('[taut] Restarting Taut Language Server...');
    if (client) {
      await client.stop();
      client = null;
    }
    const newWatcher = await startClient(vscode, outputChannel);
    context.subscriptions.push(newWatcher);
    vscode.window.showInformationMessage('Taut Language Server restarted.');
  });
  context.subscriptions.push(restartCmd);

  const debugCmd = vscode.commands.registerCommand('taut.debugFile', async () => {
    const editor = vscode.window.activeTextEditor;
    if (!editor || editor.document.languageId !== 'taut') {
      vscode.window.showWarningMessage('Open a .taut file to build & debug with Taut.');
      return;
    }
    await editor.document.save();
    const filePath = editor.document.uri.fsPath;
    const cmd = resolveTautExecutable(vscode);
    const outBin = path.join(os.tmpdir(), `taut_dbg_${path.basename(filePath, '.taut')}`);
    const { execFile } = require('child_process');
    outputChannel.appendLine(`[taut] Building DWARF debug binary: ${cmd} build ${filePath} -g --opt O0 -o ${outBin}`);
    execFile(cmd, ['build', filePath, '-g', '--opt', 'O0', '-o', outBin], async (err, stdout, stderr) => {
      if (err) {
        outputChannel.show(true);
        outputChannel.appendLine(stderr || stdout || String(err));
        vscode.window.showErrorMessage(`Taut debug build failed: ${stderr || err.message}`);
        return;
      }
      outputChannel.appendLine(stdout);
      const debugType = vscode.extensions.getExtension('vadimcn.vscode-lldb') ? 'lldb' : 'cppdbg';
      const lldbScript = path.resolve(__dirname, '..', 'lldb_taut.py');
      const gdbScript = path.resolve(__dirname, '..', 'gdb_taut.py');
      const useGdb = process.platform === 'linux' && debugType !== 'lldb';
      const launchCfg = {
        name: `Taut Debug (${path.basename(filePath)})`,
        type: debugType,
        request: 'launch',
        program: outBin,
        cwd: path.dirname(filePath),
        MIMode: useGdb ? 'gdb' : 'lldb',
      };
      if (debugType === 'lldb' && fs.existsSync(lldbScript)) {
        launchCfg.initCommands = [`command script import "${lldbScript}"`];
      } else if (useGdb && fs.existsSync(gdbScript)) {
        launchCfg.setupCommands = [{ text: `source ${gdbScript}`, ignoreFailures: true }];
      }
      await vscode.debug.startDebugging(vscode.workspace.workspaceFolders?.[0], launchCfg);
    });
  });
  context.subscriptions.push(debugCmd);

  const runTestCmd = vscode.commands.registerCommand('taut.runTest', async (filePathArg) => {
    const editor = vscode.window.activeTextEditor;
    const filePath = filePathArg || (editor && editor.document.uri.fsPath);
    if (!filePath) {
      vscode.window.showWarningMessage('Open a .taut test file to run Taut tests.');
      return;
    }
    const cmd = resolveTautExecutable(vscode);
    const term = vscode.window.createTerminal('Taut Test');
    term.show(true);
    term.sendText(`${cmd} test "${filePath}"`);
  });
  context.subscriptions.push(runTestCmd);

  const expandMacroCmd = vscode.commands.registerCommand('taut.expandMacro', async (uriArg, lineArg, colArg) => {
    if (!client) {
      vscode.window.showWarningMessage('Taut Language Server is not running.');
      return;
    }
    const editor = vscode.window.activeTextEditor;
    const uri = uriArg || (editor && editor.document.uri.toString());
    const line = typeof lineArg === 'number' ? lineArg : (editor ? editor.selection.active.line : 0);
    const character = typeof colArg === 'number' ? colArg : (editor ? editor.selection.active.character : 0);
    if (!uri) {
      return;
    }
    const resp = await client.sendRequest('taut/expandMacro', {
      textDocument: { uri },
      position: { line, character },
    });
    const content = (resp && resp.expanded) ? resp.expanded : '// No macro expansion available.';
    const doc = await vscode.workspace.openTextDocument({ content, language: 'taut' });
    await vscode.window.showTextDocument(doc, { preview: true, viewColumn: vscode.ViewColumn.Beside });
  });
  context.subscriptions.push(expandMacroCmd);
}

async function deactivate() {
  if (!client) {
    return undefined;
  }
  const c = client;
  client = null;
  return c.stop();
}

module.exports = { activate, deactivate, resolveTautExecutable };
