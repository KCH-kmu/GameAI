using UnityEngine;

/// <summary>Screen-space goal sign; adds no geometry, collider, or sensor input.</summary>
[ExecuteAlways]
[DisallowMultipleComponent]
public sealed class MazeGoalMarker : MonoBehaviour
{
    private GUIStyle labelStyle;
    private static readonly Color Gold = new Color(1f, 0.83f, 0.18f, 1f);
    private static readonly Color Ink = new Color(0.06f, 0.08f, 0.12f, 0.95f);

    private void OnGUI()
    {
        if (Application.isBatchMode || Event.current.type != EventType.Repaint) return;
        Camera view = Camera.main;
        if (view == null) return;

        Vector3 screen = view.WorldToScreenPoint(transform.position);
        if (screen.z <= 0f || !view.pixelRect.Contains(new Vector2(screen.x, screen.y))) return;

        float scale = Mathf.Clamp(Screen.height / 720f, 0.85f, 1.5f);
        Vector2 point = new Vector2(screen.x, Screen.height - screen.y);
        Rect label = new Rect(point.x - 45f * scale, point.y - 73f * scale,
            90f * scale, 30f * scale);
        label.x = Mathf.Clamp(label.x, 4f, Mathf.Max(4f, Screen.width - label.width - 4f));
        label.y = Mathf.Max(4f, label.y);

        Color previousColor = GUI.color;
        int previousDepth = GUI.depth;
        GUI.depth = -100;
        try
        {
            Vector2 stem = new Vector2(label.center.x, label.yMax);
            Vector2 tip = point + Vector2.up * -11f * scale;
            DrawLine(stem, tip, 6f * scale, Ink);
            DrawLine(stem, tip, 2f * scale, Gold);

            // Hollow diamond keeps the actual goal cube visible.
            float radius = 10f * scale;
            Vector2 top = point + Vector2.up * -radius;
            Vector2 right = point + Vector2.right * radius;
            Vector2 bottom = point + Vector2.up * radius;
            Vector2 left = point + Vector2.left * radius;
            DrawDiamond(top, right, bottom, left, 6f * scale, Ink);
            DrawDiamond(top, right, bottom, left, 2f * scale, Gold);

            Fill(label, Gold);
            Rect inside = new Rect(label.x + 2f * scale, label.y + 2f * scale,
                label.width - 4f * scale, label.height - 4f * scale);
            Fill(inside, Ink);
            if (labelStyle == null)
                labelStyle = new GUIStyle(GUI.skin.label)
                {
                    alignment = TextAnchor.MiddleCenter,
                    fontStyle = FontStyle.Bold
                };
            labelStyle.fontSize = Mathf.RoundToInt(18f * scale);
            labelStyle.normal.textColor = Gold;
            GUI.color = Color.white;
            GUI.Label(label, "GOAL", labelStyle);
        }
        finally
        {
            GUI.color = previousColor;
            GUI.depth = previousDepth;
        }
    }

    private static void Fill(Rect rect, Color color)
    {
        GUI.color = color;
        GUI.DrawTexture(rect, Texture2D.whiteTexture);
    }

    private static void DrawDiamond(Vector2 a, Vector2 b, Vector2 c, Vector2 d,
        float width, Color color)
    {
        DrawLine(a, b, width, color);
        DrawLine(b, c, width, color);
        DrawLine(c, d, width, color);
        DrawLine(d, a, width, color);
    }

    private static void DrawLine(Vector2 from, Vector2 to, float width, Color color)
    {
        Matrix4x4 previousMatrix = GUI.matrix;
        Vector2 delta = to - from;
        try
        {
            GUIUtility.RotateAroundPivot(Mathf.Atan2(delta.y, delta.x) * Mathf.Rad2Deg, from);
            Fill(new Rect(from.x, from.y - width * 0.5f, delta.magnitude, width), color);
        }
        finally { GUI.matrix = previousMatrix; }
    }
}
