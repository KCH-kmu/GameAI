using UnityEngine;

// Preview controls only: manual episode selection; never alters policy actions.
public class MazeCandidatePreviewControls : MonoBehaviour
{
    FP_0000000_Agent agent;
    void Awake(){agent=GetComponent<FP_0000000_Agent>();}
    void OnGUI()
    {
        if(agent==null)return;
        float width=Mathf.Min(680,Screen.width-16);
        GUILayout.BeginArea(new Rect(8,Screen.height-100,width,92),GUI.skin.box);
        GUILayout.Label("Validated AI | Noise OFF | Start "+(agent.CurrentSpawnIndex+1)+" | Goals "+agent.GoalsReached+" | Falls "+agent.Falls+" | Timeouts "+agent.Timeouts);
        GUILayout.BeginHorizontal();
        for(int i=0;i<8;i++)if(GUILayout.Button("Start "+(i+1),GUILayout.Height(28))){agent.ForcedSpawnIndex=i;agent.EndEpisode();}
        if(GUILayout.Button("Restart",GUILayout.Height(28)))agent.EndEpisode();
        GUILayout.EndHorizontal();
        GUILayout.Label("Last: "+agent.LastOutcome+" / "+agent.LastEpisodeSeconds.ToString("F2")+" s");
        GUILayout.EndArea();
    }
}
