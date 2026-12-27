import '@fontsource/cinzel/latin-400.css'
import '@fontsource-variable/geist/wght.css'
import '@fontsource-variable/geist-mono/wght.css'
import './styles/app.css'
import App from './Demo.svelte'

const app = new App({
  target: document.getElementById('app'),
})

export default app
