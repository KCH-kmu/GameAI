using UnityEngine;
using Unity.MLAgents;
public class MazeMatchedRunner:MonoBehaviour
{
    public float Scale=25;
    void Awake(){Time.fixedDeltaTime=.02f;Time.timeScale=Scale;Academy.Instance.InferenceSeed=901;UnityEngine.Random.InitState(901);}
    void Update(){var all=UnityEngine.Object.FindObjectsByType<MazeMatchedRecovery>(FindObjectsInactive.Include,FindObjectsSortMode.None);if(all.Length==0)return;foreach(var a in all)if(!a.Finished&&a.gameObject.activeInHierarchy)return;Time.timeScale=1;
#if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying=false;
#endif
    }
}
