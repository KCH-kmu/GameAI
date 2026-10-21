using System.Collections;
using UnityEngine;

public class ClassworkManager : MonoBehaviour
{
    [Header("Defensive Systems")]
    [SerializeField] private ProjectileInterceptor projectileInterceptor;
    [SerializeField] private LauncherEstimator launcherEstimator;

    [Header("Sequence Settings")]
    [SerializeField] private float observationDelay = 0.5f;

    private bool isProcessingProjectile;

    private void OnEnable()
    {
        EnemyLauncher.ProjectileLaunched += HandleEnemyProjectileLaunched;
    }

    private void OnDisable()
    {
        EnemyLauncher.ProjectileLaunched -= HandleEnemyProjectileLaunched;
    }

    private void HandleEnemyProjectileLaunched(
        Projectile enemyProjectile)
    {
        if (isProcessingProjectile)
        {
            return;
        }

        if (projectileInterceptor == null || launcherEstimator == null)
        {
            Debug.LogError(
                "ClassworkManager Inspector references are missing.",
                this);
            return;
        }

        projectileInterceptor.HideMarker();
        launcherEstimator.HideMarker();

        StartCoroutine(ObserveAndRespond(enemyProjectile));
    }

    private IEnumerator ObserveAndRespond(
        Projectile enemyProjectile)
    {
        isProcessingProjectile = true;

        yield return new WaitForSeconds(observationDelay);

        if (enemyProjectile == null || !enemyProjectile.IsLaunched)
        {
            Debug.LogWarning(
                "Enemy projectile disappeared before observation.");
            isProcessingProjectile = false;
            yield break;
        }

        projectileInterceptor.TryFireAt(enemyProjectile);
        launcherEstimator.TryEstimateAndFire(enemyProjectile);

        isProcessingProjectile = false;
    }
}
