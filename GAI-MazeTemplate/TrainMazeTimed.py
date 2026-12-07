"""Time curriculum: train movement with PPO while retaining the accepted policy.
Unlike variance-only fine-tuning, mean-action parameters remain trainable.
Runtime timeout and elapsed-time rewards are configured in the training scene.
"""
import TrainMazeOrbit as orbit

def install_timed():
    orbit.REFERENCE_RUN='MazeOrbitStable_01'
    orbit.TARGET_ENV_STD=.003
    orbit.install_orbit()
    orbit.install()

if __name__=='__main__':
    install_timed()
    orbit.TrainMazeImitation.main()
