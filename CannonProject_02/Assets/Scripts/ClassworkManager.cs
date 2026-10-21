using System.Collections;
using UnityEngine;

public class ClassworkManager : MonoBehaviour
{
    [Header("Scene References")]
    [SerializeField] private EnemyLauncher enemyLauncher;
    [SerializeField] private ProjectileInterceptor projectileInterceptor;
    [SerializeField] private LauncherEstimator launcherEstimator;

    [Header("Sequence Settings")]
    [SerializeField] private float startDelay = 0.75f;
    [SerializeField] private float observationDelay = 0.5f;

    private IEnumerator Start()
    {
        if (enemyLauncher == null
            || projectileInterceptor == null
            || launcherEstimator == null)
        {
            Debug.LogError(
                "ClassworkManager Inspector references are missing.",
                this);
            yield break;
        }

        yield return new WaitForSeconds(startDelay);

        Projectile enemyProjectile =
            enemyLauncher.FireProjectile();

        if (enemyProjectile == null)
        {
            yield break;
        }

        yield return new WaitForSeconds(observationDelay);

        if (enemyProjectile == null || !enemyProjectile.IsLaunched)
        {
            Debug.LogWarning(
                "Enemy projectile disappeared before observation.");
            yield break;
        }

        projectileInterceptor.TryFireAt(enemyProjectile);
        launcherEstimator.TryEstimateAndFire(enemyProjectile);
    }
}
