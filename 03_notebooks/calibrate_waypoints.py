import rtde_receive, time, json, sys

ROBOT_IP = '192.168.1.100'
HOME_Q   = [0.00, -1.57, 0.00, -1.57, 0.00, 0.00]
THRESH   = 0.08

WAYPOINTS_Q = [
    [0.00, -1.57,  0.00, -1.57,  0.00,  0.00],
    [0.50, -1.20,  0.80, -1.80, -0.50,  0.00],
    [0.80, -0.90,  1.10, -1.50, -0.80,  0.30],
    [0.00, -0.80,  1.20, -1.40,  0.00,  0.00],
    [-0.80,-0.90,  1.10, -1.50,  0.80, -0.30],
    [-0.50,-1.20,  0.80, -1.80,  0.50,  0.00],
    [0.00, -1.57,  0.00, -1.57,  0.00,  0.00],
]

speed = int(sys.argv[1]) if len(sys.argv)>1 else 100
print(f'Calibrating waypoint times at {speed}% Teach Pendant speed')
print(f'Robot must be running in loop at {speed}%')

r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)

def is_at_home(q):
    return all(abs(q[i]-HOME_Q[i]) < THRESH for i in range(6))
def is_away(q):
    return any(abs(q[i]-HOME_Q[i]) > 0.10 for i in range(6))

# Wait for home
print('Waiting for home...', end='', flush=True)
while not is_at_home(list(r.getActualQ())): time.sleep(0.02)
print(' HOME')

# Wait for departure -- this is t=0
print('Waiting for departure...', end='', flush=True)
while not is_away(list(r.getActualQ())): time.sleep(0.008)
t0 = time.time()
print(f' DEPARTED -- t=0')

arrivals = [0.0]
wp_idx = 1

while wp_idx < len(WAYPOINTS_Q):
    q = list(r.getActualQ())
    target = WAYPOINTS_Q[wp_idx]
    dist = max(abs(q[i]-target[i]) for i in range(6))
    if dist < THRESH:
        t = round(time.time()-t0, 3)
        print(f'  WP{wp_idx} reached at t={t}s')
        arrivals.append(t)
        wp_idx += 1
        time.sleep(0.05)
    time.sleep(0.008)

r.disconnect()

print(f'WAYPOINT_TIMES_speed{speed} = {arrivals}')
fname = f'waypoint_times_speed{speed:03d}.json'
with open(fname,'w') as f: json.dump({'speed':speed,'times':arrivals},f,indent=2)
print(f'Saved to {fname}')
