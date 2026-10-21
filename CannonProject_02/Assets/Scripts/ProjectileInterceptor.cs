using UnityEngine;

public class ProjectileInterceptor : MonoBehaviour
{
    [Header("Scene References")]
    [SerializeField] private Transform muzzle;
    [SerializeField] private Projectile interceptorProjectilePrefab;
    [SerializeField] private GameObject interceptionMarker;

    [Header("Interception Settings")]
    [SerializeField] private float predictionTime = 0.5f;
    [SerializeField] private float minimumPredictionTime = 0.1f;
    [SerializeField] private float muzzleFrontMargin = 0.5f;
    [SerializeField] private float extraLifetime = 1f;

    public Projectile ActiveProjectile { get; private set; }
    public Vector2 LastPredictedPoint { get; private set; }

    private void Awake()
    {
        HideMarker();
    }

    public void HideMarker()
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

        if (!TrySelectPredictionTime(
                enemyProjectile,
                out float selectedPredictionTime))
        {
            Debug.LogWarning(
                "Enemy projectile has already passed the interceptor's "
                + "valid firing area.");
            return false;
        }

        LastPredictedPoint = ProjectileMath.PositionAtTime(
            enemyProjectile.CurrentPosition,
            enemyProjectile.CurrentVelocity,
            selectedPredictionTime);

        Vector2 startPosition = new Vector2(
            muzzle.position.x,
            muzzle.position.y);

        if (LastPredictedPoint.x >= startPosition.x)
        {
            Debug.LogWarning(
                "Interception point is behind the interceptor muzzle.");
            return false;
        }

        if (!ProjectileMath.TryCalculateVelocityForTime(
                startPosition,
                LastPredictedPoint,
                selectedPredictionTime,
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
            selectedPredictionTime + extraLifetime);

        Debug.Log(
            $"Interceptor fired toward predicted point "
            + $"{LastPredictedPoint} using "
            + $"{selectedPredictionTime:F2}s prediction time.");

        return true;
    }

    private bool TrySelectPredictionTime(
        Projectile enemyProjectile,
        out float selectedPredictionTime)
    {
        selectedPredictionTime = predictionTime;

        Vector2 currentPosition = enemyProjectile.CurrentPosition;
        Vector2 currentVelocity = enemyProjectile.CurrentVelocity;

        // 적 탄환이 왼쪽으로 이동하거나 수평 속도가 거의 없다면
        // 기본 예측 시간을 그대로 사용할 수 있다.
        if (currentVelocity.x <= 0.0001f)
        {
            return selectedPredictionTime >= minimumPredictionTime;
        }

        float maximumInterceptX =
            muzzle.position.x - Mathf.Max(0f, muzzleFrontMargin);

        if (currentPosition.x >= maximumInterceptX)
        {
            selectedPredictionTime = 0f;
            return false;
        }

        float timeUntilFrontBoundary =
            (maximumInterceptX - currentPosition.x)
            / currentVelocity.x;

        selectedPredictionTime = Mathf.Min(
            predictionTime,
            timeUntilFrontBoundary);

        return selectedPredictionTime >= minimumPredictionTime;
    }
}
