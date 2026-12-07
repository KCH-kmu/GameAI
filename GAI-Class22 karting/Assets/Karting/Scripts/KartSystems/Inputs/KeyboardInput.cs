using UnityEngine;

namespace KartGame.KartSystems {
#if ENABLE_INPUT_SYSTEM
    using UnityEngine.InputSystem;
#endif

    public class KeyboardInput : BaseInput
    {
        public string TurnInputName = "Horizontal";
        public string AccelerateButtonName = "Accelerate";
        public string BrakeButtonName = "Brake";

        public override InputData GenerateInput() {
            var data = new InputData();
#if ENABLE_LEGACY_INPUT_MANAGER
            data = new InputData
            {
                Accelerate = Input.GetButton(AccelerateButtonName),
                Brake = Input.GetButton(BrakeButtonName),
                TurnInput = Input.GetAxis(TurnInputName)
            };
#endif
#if ENABLE_INPUT_SYSTEM
            var keyboard = Keyboard.current;
            if (keyboard != null)
            {
                data.Accelerate |= keyboard.wKey.isPressed || keyboard.upArrowKey.isPressed;
                data.Brake |= keyboard.sKey.isPressed || keyboard.downArrowKey.isPressed;
                bool left = keyboard.aKey.isPressed || keyboard.leftArrowKey.isPressed;
                bool right = keyboard.dKey.isPressed || keyboard.rightArrowKey.isPressed;
                if (left || right) data.TurnInput = (right ? 1f : 0f) - (left ? 1f : 0f);
            }
#endif
            return data;
        }
    }
}
