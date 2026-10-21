using UnityEngine;

public class Projectile : MonoBehaviour
{
    private Vector2 startPosition;
    private Vector2 initialVelocity;
    private Vector2 targetPosition;

    private float flightTime;
    private float elapsedTime;
    private bool launched;

    public void Launch(Vector2 start, Vector2 velocity, Vector2 target, float calculatedFlightTime)
    {
        startPosition = start;
        initialVelocity = velocity;
        targetPosition = target;
        flightTime = calculatedFlightTime;

        elapsedTime = 0f;
        launched = true;

        transform.position = new Vector3(start.x, start.y, 0f);
    }

    private void Update()
    {
        if (!launched)
        {
            return;
        }

        elapsedTime += Time.deltaTime;

        // 마지막 프레임이 비행시간을 초과하지 않도록 제한한다.
        float calculationTime = Mathf.Min(elapsedTime, flightTime);

        Vector2 calculatedPosition = ProjectileMath.PositionAtTime(startPosition, initialVelocity, calculationTime);

        transform.position = new Vector3(calculatedPosition.x, calculatedPosition.y, 0f);

        if (elapsedTime >= flightTime)
        {
            float error = Vector2.Distance(calculatedPosition, targetPosition);

            Debug.Log($"Projectile reached target. Error: {error:F3}");

            Destroy(gameObject);
        }
    }
}