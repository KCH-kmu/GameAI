using System;
using UnityEngine;
using UnityEngine.InputSystem;

public class EnemyLauncher : MonoBehaviour
{
    [Header("Scene References")]
    [SerializeField] private Transform muzzle;
    [SerializeField] private Projectile enemyProjectilePrefab;
    [SerializeField] private GameObject enemyMarker;

    [Header("Click Launch Settings")]
    [SerializeField] private float minimumArcHeight = 2f;
    [SerializeField] private float lifetimeAfterTarget = 2f;
    [SerializeField] private float minimumHorizontalDistance = 1f;
    [SerializeField] private float minimumTargetHeight = -1.9f;
    [SerializeField] private float maximumTargetHeight = 5.5f;

    // 방어 시스템에는 적 위치가 아니라 발사된 Projectile만 전달한다.
    public static event Action<Projectile> ProjectileLaunched;

    // 스폰 위치 변경은 EnemySpawnManager만 처리한다.
    public event Action<EnemyLauncher> LauncherHit;

    public Projectile ActiveProjectile { get; private set; }
    public Vector2 LastLaunchTarget { get; private set; }

    private Camera mainCamera;
    private bool canFire;

    private void Awake()
    {
        mainCamera = Camera.main;
        canFire = false;

        if (enemyMarker != null)
        {
            enemyMarker.SetActive(false);
        }
    }

    private void Update()
    {
        if (!canFire || ActiveProjectile != null)
        {
            return;
        }

        if (Mouse.current == null
            || !Mouse.current.leftButton.wasPressedThisFrame)
        {
            return;
        }

        TryFireAtMousePosition();
    }

    public void SpawnAt(Vector3 worldPosition)
    {
        if (!gameObject.activeSelf)
        {
            gameObject.SetActive(true);
        }

        transform.position = new Vector3(
            worldPosition.x,
            worldPosition.y,
            transform.position.z);

        ActiveProjectile = null;
        canFire = true;

        Debug.Log($"Enemy launcher spawned at {transform.position}.");
    }

    private void TryFireAtMousePosition()
    {
        if (mainCamera == null
            || muzzle == null
            || enemyProjectilePrefab == null)
        {
            Debug.LogError(
                "EnemyLauncher Inspector references are missing.",
                this);
            return;
        }

        Vector2 mouseScreenPosition = Mouse.current.position.ReadValue();

        float distanceToGameplayPlane = Mathf.Abs(
            muzzle.position.z - mainCamera.transform.position.z);

        Vector3 mouseWorldPosition = mainCamera.ScreenToWorldPoint(
            new Vector3(
                mouseScreenPosition.x,
                mouseScreenPosition.y,
                distanceToGameplayPlane));

        Vector2 startPosition = new Vector2(
            muzzle.position.x,
            muzzle.position.y);

        Vector2 targetPosition = new Vector2(
            mouseWorldPosition.x,
            mouseWorldPosition.y);

        if (targetPosition.x
            <= startPosition.x + minimumHorizontalDistance)
        {
            Debug.LogWarning("Click farther to the right of the enemy launcher.");
            return;
        }

        if (targetPosition.y < minimumTargetHeight
            || targetPosition.y > maximumTargetHeight)
        {
            Debug.LogWarning(
                $"Click between Y {minimumTargetHeight:F1} "
                + $"and {maximumTargetHeight:F1}.");
            return;
        }

        if (!ProjectileMath.TryCalculateArcThroughPoint(
                startPosition,
                targetPosition,
                minimumArcHeight,
                out Vector2 initialVelocity,
                out float targetPassTime))
        {
            Debug.LogWarning("Could not calculate enemy launch velocity.");
            return;
        }

        LastLaunchTarget = targetPosition;
        canFire = false;

        ShowEnemyMarker(targetPosition);

        ActiveProjectile = Instantiate(
            enemyProjectilePrefab,
            muzzle.position,
            Quaternion.identity);

        ActiveProjectile.Launch(
            startPosition,
            initialVelocity,
            ProjectileKind.Enemy,
            targetPassTime + lifetimeAfterTarget);

        Debug.Log(
            $"Enemy projectile fired through {targetPosition}. "
            + $"Calculated pass time: {targetPassTime:F2}s.");

        ProjectileLaunched?.Invoke(ActiveProjectile);
    }

    private void ShowEnemyMarker(Vector2 targetPosition)
    {
        if (enemyMarker == null)
        {
            return;
        }

        Transform markerTransform = enemyMarker.transform;

        markerTransform.position = new Vector3(
            targetPosition.x,
            targetPosition.y,
            markerTransform.position.z);

        enemyMarker.SetActive(true);
    }

    public void DestroyLauncher()
    {
        canFire = false;
        ActiveProjectile = null;

        Debug.Log("Enemy launcher hit.");

        if (LauncherHit == null)
        {
            gameObject.SetActive(false);
            return;
        }

        LauncherHit.Invoke(this);
    }
}
