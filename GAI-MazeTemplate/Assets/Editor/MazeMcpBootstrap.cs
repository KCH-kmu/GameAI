using MCPForUnity.Editor.Services;
using UnityEditor;
using UnityEngine;

// Connect this editor session to the already configured Codex stdio server.
[InitializeOnLoad]
internal static class MazeMcpBootstrap
{
    static MazeMcpBootstrap()
    {
        if (Application.isBatchMode) return;
        EditorApplication.delayCall += Connect;
    }

    private static async void Connect()
    {
        if (EditorApplication.isCompiling || EditorApplication.isUpdating)
        {
            EditorApplication.delayCall += Connect;
            return;
        }
        EditorConfigurationCache.Instance.PinStdioForSession();
        if (!MCPServiceLocator.Bridge.IsRunning)
            await MCPServiceLocator.Bridge.StartAsync();
    }
}
