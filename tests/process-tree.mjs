import { spawn } from 'node:child_process'

const ignoreTerm = process.argv.includes('--ignore-term')
const descendant = spawn(process.execPath, ['-e', `
  ${ignoreTerm ? "process.on('SIGTERM', () => {})" : ''}
  process.stdout.write('ready\\n')
  setInterval(() => {}, 1000)
`], { stdio: ['ignore', 'pipe', 'ignore'] })
descendant.stdout.once('data', () => {
  process.stdout.write(JSON.stringify({ leader: process.pid, descendant: descendant.pid }) + '\n', () => {
    if (process.argv.includes('--exit')) process.exit(0)
  })
})
setInterval(() => {}, 1000)
