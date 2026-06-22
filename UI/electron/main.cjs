const { app, BrowserWindow } = require('electron')
const path = require('path')

function createWindow () {
  const win = new BrowserWindow({
    width: 1400,
    height: 900,
    webPreferences: {
      nodeIntegration: true,
      contextIsolation: false, // For simple prototype; specific security settings can be added later
      preload: path.join(__dirname, 'preload.cjs')
    },
    titleBarStyle: 'hidden', // Custom window controls
    titleBarOverlay: {
      color: '#111827',
      symbolColor: '#9ca3af',
      height: 30
    }
  })

  // In dev, load from vite server. In prod, load index.html
  // For this prototype, we'll try to load localhost first
  win.loadURL('http://localhost:5173')
    .catch(() => {
        win.loadFile('index.html')
    })
  
  // win.webContents.openDevTools()
}

app.whenReady().then(() => {
  createWindow()

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow()
    }
  })
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit()
  }
})
