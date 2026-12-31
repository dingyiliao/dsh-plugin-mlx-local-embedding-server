import assert from 'node:assert/strict'
import { test } from 'node:test'
import { apply } from '../dist/index.js'

function running(pid) {
  try {
    process.kill(pid, 0)
    return true
  } catch (error) {
    if (error.code === 'ESRCH') return false
    throw error
  }
}

function killIfRunning(pid) {
  if (running(pid)) process.kill(pid, 'SIGKILL')
}

async function start(extra = '', stopGraceMs = 1_000) {
  let dispose
  const started = Promise.withResolvers()
  const warnings = []
  const ctx = {
    effect(acquire) { dispose = acquire() },
    logger: {
      info(message) {
        if (message.startsWith('mlx-local: {')) started.resolve(JSON.parse(message.slice('mlx-local: '.length)))
      },
      warn(message) { warnings.push(message) },
      error(message) { warnings.push(message) },
    },
  }
  apply(ctx, {
    command: `"${process.execPath}" tests/process-tree.mjs ${extra}`,
    workdir: process.cwd(),
    baseURL: 'http://127.0.0.1:8000',
    stopGraceMs,
  })
  let timeout
  let processes
  try {
    processes = await Promise.race([
      started.promise,
      new Promise((_, reject) => {
        timeout = setTimeout(() => reject(new Error(`test server did not start: ${warnings.join('; ')}`)), 5_000)
      }),
    ])
  } finally {
    clearTimeout(timeout)
  }
  return { ...processes, dispose, warnings }
}

test('unload waits for the server and its descendant', { skip: process.platform !== 'darwin' }, async () => {
  const server = await start()
  try {
    assert.ok(running(server.leader))
    assert.ok(running(server.descendant))
    await server.dispose()
    assert.equal(running(server.leader), false)
    assert.equal(running(server.descendant), false)
  } finally {
    killIfRunning(server.leader)
    killIfRunning(server.descendant)
  }
})

test('unexpected launcher exit cleans up its descendant', { skip: process.platform !== 'darwin' }, async () => {
  const server = await start('--exit')
  try {
    await server.dispose()
    assert.equal(running(server.descendant), false)
  } finally {
    killIfRunning(server.leader)
    killIfRunning(server.descendant)
  }
})

test('unload force-stops a descendant that ignores SIGTERM', { skip: process.platform !== 'darwin' }, async () => {
  const server = await start('--ignore-term', 300)
  try {
    await server.dispose()
    assert.equal(running(server.descendant), false)
  } finally {
    killIfRunning(server.leader)
    killIfRunning(server.descendant)
  }
})
