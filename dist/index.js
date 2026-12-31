import z from '@deepseek-ai/schemastery';
import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
const GROUP_POLL_MS = 50;
const DEFAULT_STOP_GRACE_MS = 5_000;
/** MLX server process manager for DSH. */
export const name = 'mlx-local';
export const inject = [];
export const Config = z.object({
    baseURL: z.string().default('http://127.0.0.1:8000'),
    command: z.string().default('uv run uvicorn app.main:app --host 127.0.0.1 --port 8000'),
    workdir: z.string().default('/Users/dylan/Workspace/AI/mlx-lm-local-demo'),
    stopGraceMs: z.number().step(1).min(100).max(60_000).default(DEFAULT_STOP_GRACE_MS),
});
function groupAlive(pid) {
    try {
        process.kill(-pid, 0);
        return true;
    }
    catch (error) {
        const code = error.code;
        if (code === 'ESRCH')
            return false;
        // macOS can report EPERM for a process group whose members are exiting.
        if (code === 'EPERM')
            return true;
        throw error;
    }
}
function signalGroup(pid, signal) {
    try {
        process.kill(-pid, signal);
    }
    catch (error) {
        if (error.code !== 'ESRCH')
            throw error;
    }
}
async function waitForGroupExit(pid, timeoutMs) {
    const end = performance.now() + timeoutMs;
    while (groupAlive(pid)) {
        const remaining = end - performance.now();
        if (remaining <= 0)
            return false;
        await delay(Math.min(GROUP_POLL_MS, remaining));
    }
    return true;
}
async function waitForClose(closed, timeoutMs) {
    let timer;
    try {
        return await Promise.race([
            closed.then(() => true),
            new Promise(resolve => { timer = setTimeout(() => resolve(false), timeoutMs); }),
        ]);
    }
    finally {
        clearTimeout(timer);
    }
}
async function stopProcessGroup(pid, closed, graceMs) {
    if (pid !== undefined) {
        signalGroup(pid, 'SIGTERM');
        if (!await waitForGroupExit(pid, graceMs)) {
            signalGroup(pid, 'SIGKILL');
            if (!await waitForGroupExit(pid, graceMs))
                throw new Error(`mlx-local: process group ${pid} survived SIGKILL`);
        }
    }
    if (!await waitForClose(closed, graceMs))
        throw new Error(`mlx-local: server process ${pid ?? 'unknown'} did not close`);
}
/** Start the MLX server as a native child process, outside DSH shell execution. */
export function apply(ctx, config) {
    if (process.platform !== 'darwin') {
        ctx.logger.warn(`mlx-local: unsupported platform ${process.platform}; MLX requires macOS, server not started`);
        return;
    }
    const resolved = config;
    const baseURL = resolved.baseURL.trim().replace(/\/$/, '');
    if (!baseURL || !/^https?:\/\//.test(baseURL))
        throw new Error('mlx-local: baseURL must be a non-empty http(s) URL');
    if (!resolved.command.trim())
        throw new Error('mlx-local: command must not be empty');
    if (!resolved.workdir.trim())
        throw new Error('mlx-local: workdir must not be empty');
    ctx.effect(() => {
        const child = spawn('/bin/zsh', ['-lc', resolved.command], {
            cwd: resolved.workdir,
            stdio: ['ignore', 'pipe', 'pipe'],
            env: { ...process.env },
            detached: true,
        });
        const pid = child.pid;
        let stopping = false;
        let stopTask;
        let resolveClosed;
        const closed = new Promise(resolve => { resolveClosed = resolve; });
        const stop = () => stopTask ??= stopProcessGroup(pid, closed, resolved.stopGraceMs);
        child.stdout?.on('data', data => ctx.logger.info('mlx-local: ' + String(data).trimEnd()));
        child.stderr?.on('data', data => ctx.logger.warn('mlx-local: ' + String(data).trimEnd()));
        child.once('error', error => ctx.logger.error('mlx-local native server failed to start: ' + String(error)));
        child.once('close', (code, signal) => {
            resolveClosed();
            if (stopping)
                return;
            ctx.logger.warn(`mlx-local server exited without an unload request (pid=${pid ?? 'unknown'}, code=${code}, signal=${signal})`);
            void stop().catch(error => ctx.logger.error(`mlx-local: failed to clean up server descendants: ${String(error)}`));
        });
        return async () => {
            stopping = true;
            await stop();
            ctx.logger.info(`mlx-local server process group ${pid ?? 'unknown'} stopped during plugin unload`);
        };
    });
}
//# sourceMappingURL=index.js.map