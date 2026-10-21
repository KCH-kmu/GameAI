using UnityEngine;

public static class ProjectileMath
{
    public const float GravityMagnitude = 9.81f;

    public static readonly Vector2 Gravity =
        new Vector2(0f, -GravityMagnitude);

    // PDF의 Equation 1
    public static Vector2 PositionAtTime(
        Vector2 startPosition,
        Vector2 initialVelocity,
        float time)
    {
        return startPosition
             + initialVelocity * time
             + 0.5f * Gravity * time * time;
    }

    // 고정 발사각을 사용해 초기 속도와 비행시간을 계산한다.
    public static bool TryCalculateLaunch(
        Vector2 startPosition,
        Vector2 targetPosition,
        float angleDegrees,
        out Vector2 initialVelocity,
        out float flightTime)
    {
        initialVelocity = Vector2.zero;
        flightTime = 0f;

        float horizontalDistance =
            targetPosition.x - startPosition.x;

        // 현재 과제에서는 대포 오른쪽으로만 발사한다.
        if (horizontalDistance <= 0.01f)
        {
            return false;
        }

        float verticalDistance =
            targetPosition.y - startPosition.y;

        float angleRadians = angleDegrees * Mathf.Deg2Rad;
        float cosAngle = Mathf.Cos(angleRadians);
        float sinAngle = Mathf.Sin(angleRadians);
        float tanAngle = Mathf.Tan(angleRadians);

        if (Mathf.Abs(cosAngle) < 0.001f)
        {
            return false;
        }

        float denominator =
            2f
            * cosAngle
            * cosAngle
            * (horizontalDistance * tanAngle - verticalDistance);

        if (denominator <= 0.0001f)
        {
            return false;
        }

        float speedSquared =
            GravityMagnitude
            * horizontalDistance
            * horizontalDistance
            / denominator;

        if (speedSquared <= 0f
            || float.IsNaN(speedSquared)
            || float.IsInfinity(speedSquared))
        {
            return false;
        }

        float speed = Mathf.Sqrt(speedSquared);

        initialVelocity = new Vector2(
            speed * cosAngle,
            speed * sinAngle);

        return TryCalculateFlightTime(
            startPosition,
            targetPosition,
            initialVelocity,
            out flightTime);
    }

    // PDF의 Equation 2를 이용해 목표 높이에 도달하는 시간을 계산한다.
    private static bool TryCalculateFlightTime(
        Vector2 startPosition,
        Vector2 targetPosition,
        Vector2 initialVelocity,
        out float flightTime)
    {
        flightTime = 0f;

        float a = 0.5f * Gravity.y;
        float b = initialVelocity.y;
        float c = startPosition.y - targetPosition.y;

        float discriminant = b * b - 4f * a * c;

        if (discriminant < -0.0001f)
        {
            return false;
        }

        discriminant = Mathf.Max(0f, discriminant);

        float squareRoot = Mathf.Sqrt(discriminant);
        float equationDenominator = 2f * a;

        float time1 =
            (-b + squareRoot) / equationDenominator;

        float time2 =
            (-b - squareRoot) / equationDenominator;

        float expectedHorizontalTime =
            (targetPosition.x - startPosition.x)
            / initialVelocity.x;

        float selectedTime = SelectClosestPositiveTime(
            time1,
            time2,
            expectedHorizontalTime);

        if (float.IsInfinity(selectedTime))
        {
            return false;
        }

        // 선택한 시간에서 수평 위치도 목표와 맞는지 확인한다.
        Vector2 verificationPosition = PositionAtTime(
            startPosition,
            initialVelocity,
            selectedTime);

        if (Mathf.Abs(
                verificationPosition.x - targetPosition.x) > 0.02f)
        {
            return false;
        }

        flightTime = selectedTime;
        return true;
    }

    private static float SelectClosestPositiveTime(
        float time1,
        float time2,
        float expectedTime)
    {
        float selectedTime = float.PositiveInfinity;

        if (time1 > 0.0001f)
        {
            selectedTime = time1;
        }

        if (time2 > 0.0001f
            && Mathf.Abs(time2 - expectedTime)
            < Mathf.Abs(selectedTime - expectedTime))
        {
            selectedTime = time2;
        }

        return selectedTime;
    }
}