# ZMQ REQ client: connects to tcp://localhost:5555, sends "get_cube_pos" once/sec and prints the reply.
# Run after starting ARH2_scene_zmq-server.py.
import zmq
import time

context = zmq.Context()
socket = context.socket(zmq.REQ)
socket.connect("tcp://localhost:5555")

while True:
    socket.send_string("get_cube_pos")
    message = socket.recv_string()
    print("Received:", message)
    time.sleep(1)

