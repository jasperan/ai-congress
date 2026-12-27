import { createSocket } from './useSocket.js'
import { applyFrame, openSession } from './session.js'

/**
 * Put a question to the council. `onChange` receives the session after every
 * frame. The returned function stops the models: closing the socket makes the
 * server cancel the run.
 */
export function convene(question, request, onChange) {
  let session = openSession(question, request.mode)
  let open = true
  onChange(session)
  const socket = createSocket('/ws/chat', {
    onMessage: (frame) => {
      if (!open) return
      session = applyFrame(session, frame)
      onChange(session)
      if (frame.type === 'end' || frame.type === 'error') stop()
    },
  })
  function stop() {
    open = false
    socket.close()
  }
  socket.send({ prompt: question, ...request })
  return stop
}
