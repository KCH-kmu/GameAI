"""PPO plus balanced, temporally aligned success demonstrations."""
import TrainMazeImitation
from MazeBalancedDemonstrations import balanced_demo_to_buffer
TrainMazeImitation.bc_module.demo_to_buffer=balanced_demo_to_buffer
if __name__=='__main__':
    TrainMazeImitation.main()
