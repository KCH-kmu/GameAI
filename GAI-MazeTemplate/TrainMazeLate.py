import TrainMazeShared
from MazeLateDemonstrations import late_demo_to_buffer
from MazeExactBudget import install
TrainMazeShared.REFERENCE_CHECKPOINT='results/MazeJunction_01/MazePurePolicy/checkpoint.pt'
TrainMazeShared.TrainMazeImitation.bc_module.demo_to_buffer=late_demo_to_buffer
if __name__=='__main__':
    install()
    TrainMazeShared.TrainMazeImitation.main()
