using UnityEngine;

// Only attached to the supplemental human demonstration scene.
public class Class20ManualDemo : MonoBehaviour
{
    public int Successes { get; private set; }
    public int Failures { get; private set; }
    public int Episode { get; private set; }
    public float Offset { get; private set; }
    public void Begin(bool success, bool failed)
    {
        if (success) Successes++;
        else if (failed) Failures++;
        Episode++;
    }
    public void GetLayout(out Vector3 agent, out Vector3 ball, out Vector3 goal)
    {
        float[] angles = { 90f, -90f, 150f, -150f, 180f };
        Offset = angles[(Episode - 1) % angles.Length];
        var rotation = Quaternion.Euler(0, Random.Range(0f,360f),0);
        ball = new Vector3(Random.Range(-0.5f,0.5f),0.5f,Random.Range(-0.5f,0.5f));
        goal = ball + rotation * Vector3.right * 3f;
        agent = ball + rotation * Quaternion.Euler(0,Offset,0) * Vector3.left * Random.Range(1.8f,2.2f);
    }
    void OnGUI()
    {
        var style = new GUIStyle(GUI.skin.label) { fontSize=18 };
        style.normal.textColor=Color.white;
        GUI.Box(new Rect(8,8,500,100), "");
        GUI.Label(new Rect(18,15,480,90),
            "HUMAN DEMO | Success: " + Successes + " / 25 | Fail: " + Failures +
            "\nStart: " + (Mathf.Abs(Offset)==90 ? "SIDE" : "FRONT") +
            " | WASD / Arrow keys\nAlign behind ball without contact, then push.\nAfter 20-30 successes: STOP Play to save.", style);
    }
}
