using UnityEngine;
public class MazeWallRecordingRunner:MonoBehaviour
{
    MazeWallRecoveryRecorder[] recorders;
    void Start(){recorders=Object.FindObjectsByType<MazeWallRecoveryRecorder>(FindObjectsSortMode.None);Time.timeScale=25;Time.fixedDeltaTime=.02f;}
    void Update(){if(recorders==null||recorders.Length==0)return;foreach(var r in recorders)if(!r.Finished)return;Time.timeScale=1;
#if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying=false;
#endif
    }
}
