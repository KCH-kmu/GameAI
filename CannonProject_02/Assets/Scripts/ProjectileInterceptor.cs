using UnityEngine;

public class ProjectileInterceptor : MonoBehaviour
{
    [Header("Scene References")]
    [SerializeField] private Transform muzzle;
    [SerializeField] private Projectile interceptorProjectilePrefab;
    [SerializeField] private GameObject interceptionMarker;

    [Header("Interception Settings")]
    [SerializeField] private float predictionTime = 0.9f;
    [SerializeField] private float extraLifetime = 1f;

    public Projectile ActiveProjectile { get; private set; }
    public Vector2 LastPredictedPoint { get; private set; }

    private void Awake()
    {
        if (interceptionMarker != null)
        {
            interceptionMarker.SetActive(false);
        }
    }

    public bool TryFireAt(Projectile enemyProjectile)
    {
        if (muzzle == null
            || interceptorProjectilePrefab == null
            || interceptionMarker == null)
        {
            Debug.LogError(
                "ProjectileInterceptor Inspector references are missing.",
                this);
            return false;
        }

        if (enemyProjectile == null || !enemyProjectile.IsLaunched)
        {
            return false;
        }

        LastPredictedPoint = ProjectileMath.PositionAtTime(
            enemyProjectile.CurrentPosition,
            enemyProjectile.CurrentVelocity,
            predictionTime);

        Vector2 startPosition = new Vector2(
            muzzle.position.x,
            muzzle.position.y);

        if (!ProjectileMath.TryCalculateVelocityForTime(
                startPosition,
                LastPredictedPoint,
                predictionTime,
                out Vector2 initialVelocity))
        {
            Debug.LogWarning("Could not calculate interceptor velocity.");
            return false;
        }

        interceptionMarker.transform.position = new Vector3(
            LastPredictedPoint.x,
            LastPredictedPoint.y,
            0f);
        interceptionMarker.SetActive(true);

        ActiveProjectile = Instantiate(
            interceptorProjectilePrefab,
            muzzle.position,
            Quaternion.identity);

        ActiveProjectile.Launch(
            startPosition,
            initialVelocity,
            ProjectileKind.Interceptor,
            predictionTime + extraLifetime);

        Debug.Log(
            $"Interceptor fired toward predicted point "
            + $"{LastPredictedPoint}.");

        return true;
    }
}
