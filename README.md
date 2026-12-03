# Definitions
### Core / worker:
    The Jetson has 4CPU cores. A worker reconstructs holograms one after another.
### m: 
    Cores in use
### Trip:
    The test that decides if it's too hot
### Dwell (ds, dc)
    Minimum time to stay on one core (ds) or four (dc) 
### Epoch (E):
    15 second slices, each epoch tries one arm and starts back on four cores
### Arm /bandit:
    Arm is a set of four tuples, bandit picks an arm each epoch: usually the best so far, sometimes a random one (epsilon = 25%).

* Some of these I wrote a long long time ago, so I don't quite remember what exactly I did. I will go through them a bit more. 