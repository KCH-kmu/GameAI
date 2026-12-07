using UnityEngine;

using UnityEditor;

namespace Unity.Tutorials
{
    /// <summary>
    /// Implement your Tutorial callbacks here.
    /// </summary>
    public class TutorialCallbacks : ScriptableObject
    {
        public Unity.Tutorials.Editor.FutureObjectReference futureJumpInstance = default;
        public Unity.Tutorials.Editor.FutureObjectReference futureBotInstance = default;

        /// <summary>
        /// Keeps the Jump selected during a tutorial. 
        /// </summary>
        public void KeepJumpSelected()
        {
            SelectSpawnedGameObject(futureJumpInstance);
        }

        /// <summary>
        /// Keeps the Bot selected during a tutorial. 
        /// </summary>
        public void KeepBotSelected()
        {
            SelectSpawnedGameObject(futureBotInstance);
        }


        /// <summary>
        /// Selects a GameObject in the scene, marking it as the active object for selection
        /// </summary>
        /// <param name="futureObjectReference"></param>
        public void SelectSpawnedGameObject(Unity.Tutorials.Editor.FutureObjectReference futureObjectReference)
        {
            if (futureObjectReference.SceneObjectReference == null) { return; }
            Selection.activeObject = futureObjectReference.SceneObjectReference.ReferencedObjectAsGameObject;
        }

        public void SelectMoveTool()
        {
            Tools.current = Tool.Move;
        }

        public void SelectRotateTool()
        {
            Tools.current = Tool.Rotate;
        }

        public void StartTutorial(Unity.Tutorials.Editor.Tutorial tutorial)
        {
            Unity.Tutorials.Editor.TutorialWindowUtils.StartTutorial(tutorial);
        }
    }
}
