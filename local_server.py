from app.main import app,MODE
from fastapi.staticfiles import StaticFiles
if MODE!='local':raise RuntimeError('Local review only')
app.mount('/',StaticFiles(directory='frontend/dist',html=True),name='website')
