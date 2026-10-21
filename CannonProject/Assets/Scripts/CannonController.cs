using UnityEngine;
using UnityEngine.InputSystem;

public class CannonController : MonoBehaviour
{
    [Header("Scene References")]
    [SerializeField] private Transform muzzle;
    [SerializeField] private Projectile projectilePrefab;
    [SerializeField] private GameObject targetMarker;

    [Header("Launch Settings")]
    [SerializeField] private float launchAngleDegrees = 45f;
    [SerializeField] private float targetY = -1.85f;
    [SerializeField] private float minimumHorizontalDistance = 0.5f;

    private Camera mainCamera;
    private Projectile activeProjectile;

    private void Awake()
    {
        mainCamera = Camera.main;

        if (targetMarker != null)
        {
            targetMarker.SetActive(false);
        }
    }

    private void Update()
    {
        if (Mouse.current == null)
        {
            return;
        }

        if (!Mouse.current.leftButton.wasPressedThisFrame)
        {
            return;
        }

        // 한 발이 비행 중일 때는 다음 발사를 막는다.
        if (activeProjectile != null)
        {
            return;
        }

        TryFireAtMousePosition();
    }

    private void TryFireAtMousePosition()
    {
        if (mainCamera == null || muzzle == null || projectilePrefab == null || targetMarker == null)
        {
            Debug.LogError("CannonController Inspector references are missing.");
            return;
        }

        Vector2 mouseScreenPosition = Mouse.current.position.ReadValue();

        float distanceToGameplayPlane = Mathf.Abs(muzzle.position.z - mainCamera.transform.position.z);

        Vector3 mouseWorldPosition = mainCamera.ScreenToWorldPoint(new Vector3(mouseScreenPosition.x, mouseScreenPosition.y, distanceToGameplayPlane));

        Vector2 startPosition = new Vector2(muzzle.position.x, muzzle.position.y);

        // 클릭한 X만 사용하고 목표 높이는 지면 위로 고정한다.
        Vector2 targetPosition = new Vector2(mouseWorldPosition.x, targetY);

        // 대포의 왼쪽 또는 너무 가까운 클릭은 무시한다.
        if (targetPosition.x <= startPosition.x + minimumHorizontalDistance)
        {
            return;
        }

        bool canReachTarget = ProjectileMath.TryCalculateLaunch(startPosition, targetPosition, launchAngleDegrees, out Vector2 initialVelocity, out float flightTime);

        if (!canReachTarget)
        {
            Debug.LogWarning("The selected target is unreachable.");
            return;
        }

        targetMarker.transform.position = new Vector3(targetPosition.x, targetPosition.y, 0f);

        targetMarker.SetActive(true);

        activeProjectile = Instantiate(projectilePrefab, muzzle.position, Quaternion.identity);

        activeProjectile.Launch(startPosition, initialVelocity, targetPosition, flightTime);
    }
}