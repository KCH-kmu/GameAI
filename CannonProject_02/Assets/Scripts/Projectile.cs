using UnityEngine;

public enum ProjectileKind
{
    Neutral,
    Enemy,
    Interceptor,
    Counter
}

[RequireComponent(typeof(Rigidbody2D))]
[RequireComponent(typeof(CircleCollider2D))]
public class Projectile : MonoBehaviour
{
    private Vector2 startPosition;
    private Vector2 initialVelocity;
    private Vector2 targetPosition;

    private float lifetime;
    private float elapsedTime;
    private bool launched;
    private bool reportTargetError;

    private Rigidbody2D projectileRigidbody;

    public Vector2 CurrentPosition =>
        ProjectileMath.PositionAtTime(
            startPosition,
            initialVelocity,
            elapsedTime);

    public Vector2 CurrentVelocity =>
        ProjectileMath.VelocityAtTime(
            initialVelocity,
            elapsedTime);

    public Vector2 InitialVelocity => initialVelocity;
    public float ElapsedTime => elapsedTime;
    public bool IsLaunched => launched;
    public ProjectileKind Kind { get; private set; }

    private void Awake()
    {
        projectileRigidbody = GetComponent<Rigidbody2D>();
        projectileRigidbody.useFullKinematicContacts = true;
    }

    // 기존 PDF 과제의 CannonController와 호환되는 발사 함수다.
    public void Launch(
        Vector2 start,
        Vector2 velocity,
        Vector2 target,
        float calculatedFlightTime)
    {
        targetPosition = target;
        reportTargetError = true;

        BeginLaunch(
            start,
            velocity,
            ProjectileKind.Neutral,
            calculatedFlightTime);
    }

    // DOCX 과제용 발사 함수다.
    public void Launch(
        Vector2 start,
        Vector2 velocity,
        ProjectileKind projectileKind,
        float maximumLifetime)
    {
        targetPosition = Vector2.zero;
        reportTargetError = false;

        BeginLaunch(
            start,
            velocity,
            projectileKind,
            maximumLifetime);
    }

    private void BeginLaunch(
        Vector2 start,
        Vector2 velocity,
        ProjectileKind projectileKind,
        float maximumLifetime)
    {
        startPosition = start;
        initialVelocity = velocity;
        Kind = projectileKind;

        lifetime = Mathf.Max(0.01f, maximumLifetime);
        elapsedTime = 0f;
        launched = true;

        if (projectileRigidbody != null)
        {
            projectileRigidbody.position = start;
        }
        else
        {
            transform.position = new Vector3(start.x, start.y, 0f);
        }
    }

    private void FixedUpdate()
    {
        if (!launched)
        {
            return;
        }

        elapsedTime += Time.fixedDeltaTime;

        float calculationTime = Mathf.Min(elapsedTime, lifetime);

        Vector2 calculatedPosition = ProjectileMath.PositionAtTime(
            startPosition,
            initialVelocity,
            calculationTime);

        if (projectileRigidbody != null)
        {
            projectileRigidbody.MovePosition(calculatedPosition);
        }
        else
        {
            transform.position = new Vector3(
                calculatedPosition.x,
                calculatedPosition.y,
                0f);
        }

        if (elapsedTime < lifetime)
        {
            return;
        }

        launched = false;

        if (reportTargetError)
        {
            float error = Vector2.Distance(
                calculatedPosition,
                targetPosition);

            Debug.Log($"Projectile reached target. Error: {error:F3}");
        }

        Destroy(gameObject);
    }

    private void OnTriggerEnter2D(Collider2D other)
    {
        if (!launched)
        {
            return;
        }

        Projectile otherProjectile = other.GetComponent<Projectile>();

        if (otherProjectile != null
            && otherProjectile.IsLaunched
            && IsEnemyInterceptorPair(Kind, otherProjectile.Kind))
        {
            launched = false;
            otherProjectile.launched = false;

            Debug.Log("Enemy projectile intercepted.");

            Destroy(otherProjectile.gameObject);
            Destroy(gameObject);
            return;
        }

        if (Kind != ProjectileKind.Counter)
        {
            return;
        }

        EnemyLauncher enemyLauncher =
            other.GetComponentInParent<EnemyLauncher>();

        if (enemyLauncher == null)
        {
            return;
        }

        launched = false;
        enemyLauncher.DestroyLauncher();
        Destroy(gameObject);
    }

    private static bool IsEnemyInterceptorPair(
        ProjectileKind first,
        ProjectileKind second)
    {
        return (first == ProjectileKind.Enemy
                && second == ProjectileKind.Interceptor)
            || (first == ProjectileKind.Interceptor
                && second == ProjectileKind.Enemy);
    }
}
