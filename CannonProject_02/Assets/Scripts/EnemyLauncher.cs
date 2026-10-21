using UnityEngine;

public class EnemyLauncher : MonoBehaviour
{
    [Header("Scene References")]
    [SerializeField] private Transform muzzle;
    [SerializeField] private Projectile enemyProjectilePrefab;

    [Header("Launch Settings")]
    [SerializeField] private Vector2 initialVelocity =
        new Vector2(8f, 10f);
    [SerializeField] private float projectileLifetime = 5f;

    public Projectile ActiveProjectile { get; private set; }

    public Projectile FireProjectile()
    {
        if (muzzle == null || enemyProjectilePrefab == null)
        {
            Debug.LogError(
                "EnemyLauncher Inspector references are missing.",
                this);
            return null;
        }

        if (ActiveProjectile != null)
        {
            return ActiveProjectile;
        }

        Vector2 startPosition = new Vector2(
            muzzle.position.x,
            muzzle.position.y);

        ActiveProjectile = Instantiate(
            enemyProjectilePrefab,
            muzzle.position,
            Quaternion.identity);

        ActiveProjectile.Launch(
            startPosition,
            initialVelocity,
            ProjectileKind.Enemy,
            projectileLifetime);

        Debug.Log("Enemy projectile fired.");

        return ActiveProjectile;
    }

    public void DestroyLauncher()
    {
        Debug.Log("Enemy launcher destroyed.");
        gameObject.SetActive(false);
    }
}
