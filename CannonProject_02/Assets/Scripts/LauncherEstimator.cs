using UnityEngine;

public class LauncherEstimator : MonoBehaviour
{
    [Header("Scene References")]
    [SerializeField] private Transform muzzle;
    [SerializeField] private Projectile counterProjectilePrefab;
    [SerializeField] private GameObject estimatedLauncherMarker;

    [Header("Estimation Settings")]
    [Tooltip("Known launch height only. Do not reference EnemyLauncher Transform.")]
    [SerializeField] private float knownLaunchHeight = -1.4f;
    [SerializeField] private float counterFlightTime = 1.2f;
    [SerializeField] private float extraLifetime = 1f;

    public Projectile ActiveProjectile { get; private set; }
    public Vector2 LastEstimatedPosition { get; private set; }
    public float LastEstimatedFlightTime { get; private set; }

    private void Awake()
    {
        HideMarker();
    }

    public void HideMarker()
    {
        if (estimatedLauncherMarker != null)
        {
            estimatedLauncherMarker.SetActive(false);
        }
    }

    public bool TryEstimateAndFire(Projectile enemyProjectile)
    {
        if (muzzle == null
            || counterProjectilePrefab == null
            || estimatedLauncherMarker == null)
        {
            Debug.LogError(
                "LauncherEstimator Inspector references are missing.",
                this);
            return false;
        }

        if (enemyProjectile == null || !enemyProjectile.IsLaunched)
        {
            return false;
        }

        if (!ProjectileMath.TryEstimateLaunchPosition(
                enemyProjectile.CurrentPosition,
                enemyProjectile.CurrentVelocity,
                knownLaunchHeight,
                out Vector2 estimatedPosition,
                out float estimatedFlightTime))
        {
            Debug.LogWarning("Could not estimate enemy launch position.");
            return false;
        }

        LastEstimatedPosition = estimatedPosition;
        LastEstimatedFlightTime = estimatedFlightTime;

        estimatedLauncherMarker.transform.position = new Vector3(
            estimatedPosition.x,
            estimatedPosition.y,
            0f);
        estimatedLauncherMarker.SetActive(true);

        Vector2 startPosition = new Vector2(
            muzzle.position.x,
            muzzle.position.y);

        if (!ProjectileMath.TryCalculateVelocityForTime(
                startPosition,
                estimatedPosition,
                counterFlightTime,
                out Vector2 counterVelocity))
        {
            Debug.LogWarning("Could not calculate counter-projectile velocity.");
            return false;
        }

        ActiveProjectile = Instantiate(
            counterProjectilePrefab,
            muzzle.position,
            Quaternion.identity);

        ActiveProjectile.Launch(
            startPosition,
            counterVelocity,
            ProjectileKind.Counter,
            counterFlightTime + extraLifetime);

        Debug.Log(
            $"Estimated launcher position: {estimatedPosition}, "
            + $"observed flight time: {estimatedFlightTime:F3}s.");

        return true;
    }
}
