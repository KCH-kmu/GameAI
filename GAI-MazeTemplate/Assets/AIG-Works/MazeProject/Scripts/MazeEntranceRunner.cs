using UnityEngine;
public class MazeEntranceRunner:MonoBehaviour
{
    void Awake(){Time.fixedDeltaTime=.02f;Time.timeScale=25;UnityEngine.Random.InitState(97);}
    void Update(){var recorders=UnityEngine.Object.FindObjectsByType<MazeEntranceRecorder>(FindObjectsInactive.Include,FindObjectsSortMode.None);
        if(recorders.Length!=32)return;foreach(var r in recorders)if(!r.Finished)return;
        Time.timeScale=1;
#if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying=false;
#endif
    }
}
