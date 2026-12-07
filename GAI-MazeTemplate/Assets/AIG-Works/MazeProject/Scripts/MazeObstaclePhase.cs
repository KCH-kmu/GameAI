using UnityEngine;

// Evaluation-only: starts the existing obstacle animations at a given normalized phase.
// Does not change obstacle location, size, speed or animation clips.
public class MazeObstaclePhase : MonoBehaviour
{
    [Range(0f, 1f)] public float Phase;

    void Start()
    {
        foreach (var animator in GetComponentsInChildren<Animator>())
        {
            var state = animator.GetCurrentAnimatorStateInfo(0);
            animator.Play(state.fullPathHash, 0, Phase);
        }
    }
}
