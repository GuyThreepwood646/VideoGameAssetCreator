// Tests for how the launcher starts things (services.js): the graphics engines are the backend's to start.
// Run: node desktop/services.test.js
'use strict';
const assert = require('assert');
const path = require('path');
const EventEmitter = require('events');
const cp = require('child_process');
const fs = require('fs');

const spawned = [];
cp.spawn = (exe, args, opts) => {
  spawned.push({ exe, args, env: opts.env });
  return Object.assign(new EventEmitter(), { pid: 0 });
};
const { Supervisor } = require('./services'); // after the stub: services.js takes spawn when it loads

const cfg = {
  projectRoot: __dirname,
  resolve: (p) => path.resolve(__dirname, p),
  comfyA: { name: 'A', url: 'http://127.0.0.1:1' },
  comfyB: { name: 'B', url: 'http://127.0.0.1:1', startScript: 'services.js' },
  backend: { name: 'Backend', url: 'http://127.0.0.1:1', healthPath: '/api/health', python: process.execPath, args: [], cwd: '.', log: 'unused.log' },
  frontend: { name: 'UI' },
};

const sup = new Supervisor(cfg);
const asked = [];
sup.startViaBackend = (i) => asked.push(i);

// An old startScript setting is not run: B waits for the backend, then the backend is asked to start it.
sup.startComfyB();
assert.deepStrictEqual([spawned.length, asked.length], [0, 0]);
assert.strictEqual(sup.autoStarted.comfyB, false);
sup.backendUp = true;
sup.startComfyB();
assert.deepStrictEqual(asked, ['b']);
assert.strictEqual(spawned.length, 0);

// The backend the launcher starts is told to start every enabled engine.
const realWrite = fs.writeSync;
sup._openLog = () => ({ fd: -1, path: 'unused.log' });
fs.writeSync = () => 0;
sup.startBackend();
fs.writeSync = realWrite;
assert.strictEqual(spawned.length, 1);
assert.strictEqual(spawned[0].env.VGAC_START_ENGINES, '1');
// An engine B the backend started and that is stopped later is not asked for again.
require('./procs').findProcesses = async () => []; // no PowerShell here
(async () => {
  const b = new Supervisor(cfg);
  let started = 0;
  b.backendUp = true;
  b.gpuSource = 'backend';
  b.gpus = { b: { enabled: true, state: 'running', owned: true, canStart: true } };
  await b._applyStartable('comfyB', { ok: true }, () => started++);
  b.gpus.b.state = 'stopped';
  await b._applyStartable('comfyB', { ok: false }, () => started++);
  assert.strictEqual(started, 0);
  console.log('services.test.js: ok');
})().catch((e) => { console.error(e); process.exit(1); });
