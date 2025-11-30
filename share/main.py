import asyncio
from typing import Optional

import uvicorn
from fastapi import FastAPI, WebSocket
from multiprocessing import Process, Queue, Event

from realtime_focus_monitor import realtime_focus_monitor

app = FastAPI()

client_connected = False

# Create a Queue for IPC between OpenCV model and WebSocket server
queue = Queue()
event = Event()
opencv_process: Optional[Process] = None

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global client_connected, opencv_process, event

    if client_connected:
        await websocket.close(code=1000)
        return

    await websocket.accept()
    client_connected = True

    if opencv_process is None or not opencv_process.is_alive():
        event.clear()
        opencv_process = Process(target=realtime_focus_monitor, args=(queue, event))
        opencv_process.start()

    try:
        while True:
            # Get processed result from OpenCV model (via Queue)
            if not queue.empty():
                result = queue.get()
                # Broadcast the result to all connected WebSocket clients
                await websocket.send_text(f"{result}")

            # Add a small sleep to avoid busy-waiting
            await asyncio.sleep(1)
    except Exception as e:
        print(e)
    finally:
        client_connected = False
        event.set()
        opencv_process.join()
        opencv_process = None



if __name__ == "__main__":
    # Use Uvicorn to run the FastAPI app
    uvicorn.run(app, host="0.0.0.0", port=8000)
