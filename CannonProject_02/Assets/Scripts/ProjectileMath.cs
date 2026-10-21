using UnityEngine;

public static class ProjectileMath
{
    public const float GravityMagnitude = 9.81f;

    public static readonly Vector2 Gravity =
        new Vector2(0f, -GravityMagnitude);

    // p(t) = p0 + v0 * t + 0.5 * g * t^2
    public static Vector2 PositionAtTime(
        Vector2 startPosition,
        Vector2 initialVelocity,
        float time)
    {
        return startPosition
             + initialVelocity * time
             + 0.5f * Gravity * time * time;
    }

    // v(t) = v0 + g * t
    public static Vector2 VelocityAtTime(
        Vector2 initialVelocity,
        float time)
    {
        return initialVelocity + Gravity * time;
    }

    // 지정한 시간 뒤 목표 지점에 도착하는 데 필요한 초기 속도를 계산한다.
    public static bool TryCalculateVelocityForTime(
        Vector2 startPosition,
        Vector2 targetPosition,
        float flightTime,
        out Vector2 initialVelocity)
    {
        initialVelocity = Vector2.zero;

        if (flightTime <= 0.0001f
            || float.IsNaN(flightTime)
            || float.IsInfinity(flightTime))
        {
            return false;
        }

        initialVelocity =
            (targetPosition
             - startPosition
             - 0.5f * Gravity * flightTime * flightTime)
            / flightTime;

        return IsFinite(initialVelocity.x)
            && IsFinite(initialVelocity.y);
    }

    // 도착 시간을 지정하지 않고, 목표보다 높은 정점을 갖는 포물선의
    // 초기 속도와 목표 통과 시간을 계산한다.
    public static bool TryCalculateArcThroughPoint(
        Vector2 startPosition,
        Vector2 targetPosition,
        float minimumArcHeight,
        out Vector2 initialVelocity,
        out float passTime)
    {
        initialVelocity = Vector2.zero;
        passTime = 0f;

        float horizontalDistance =
            targetPosition.x - startPosition.x;

        if (horizontalDistance <= 0.01f)
        {
            return false;
        }

        float apexHeight =
            Mathf.Max(startPosition.y, targetPosition.y)
            + Mathf.Max(0.01f, minimumArcHeight);

        float initialVerticalVelocity = Mathf.Sqrt(
            2f
            * GravityMagnitude
            * (apexHeight - startPosition.y));

        float verticalDistance =
            targetPosition.y - startPosition.y;

        float discriminant =
            initialVerticalVelocity * initialVerticalVelocity
            - 2f * GravityMagnitude * verticalDistance;

        if (discriminant < 0f)
        {
            return false;
        }

        // 큰 해를 선택해 발사체가 정점을 지난 뒤 클릭 지점을 통과하게 한다.
        passTime =
            (initialVerticalVelocity + Mathf.Sqrt(discriminant))
            / GravityMagnitude;

        if (passTime <= 0.0001f || !IsFinite(passTime))
        {
            passTime = 0f;
            return false;
        }

        initialVelocity = new Vector2(
            horizontalDistance / passTime,
            initialVerticalVelocity);

        return IsFinite(initialVelocity.x)
            && IsFinite(initialVelocity.y);
    }

    // 현재 발사체 상태를 과거 방향으로 계산하여 알려진 발사 높이의 원점을 찾는다.
    public static bool TryEstimateLaunchPosition(
        Vector2 currentPosition,
        Vector2 currentVelocity,
        float knownLaunchHeight,
        out Vector2 estimatedLaunchPosition,
        out float timeSinceLaunch)
    {
        estimatedLaunchPosition = Vector2.zero;
        timeSinceLaunch = 0f;

        // knownY = currentY - currentVy*t + 0.5*gravityY*t^2
        float a = 0.5f * Gravity.y;
        float b = -currentVelocity.y;
        float c = currentPosition.y - knownLaunchHeight;

        float discriminant = b * b - 4f * a * c;

        if (discriminant < -0.0001f)
        {
            return false;
        }

        discriminant = Mathf.Max(0f, discriminant);

        float squareRoot = Mathf.Sqrt(discriminant);
        float denominator = 2f * a;

        float time1 = (-b + squareRoot) / denominator;
        float time2 = (-b - squareRoot) / denominator;

        // 같은 높이를 두 번 지났다면 더 오래 전의 교차점이 원래 발사점이다.
        timeSinceLaunch = SelectLargestPositiveTime(time1, time2);

        if (float.IsInfinity(timeSinceLaunch))
        {
            timeSinceLaunch = 0f;
            return false;
        }

        estimatedLaunchPosition =
            currentPosition
            - currentVelocity * timeSinceLaunch
            + 0.5f * Gravity * timeSinceLaunch * timeSinceLaunch;

        // 부동소수점 오차로 표시점이 지면에서 어긋나지 않게 한다.
        estimatedLaunchPosition.y = knownLaunchHeight;

        return IsFinite(estimatedLaunchPosition.x)
            && IsFinite(estimatedLaunchPosition.y);
    }

    // 기존 PDF 과제용: 고정 발사각을 사용해 초기 속도와 비행시간을 계산한다.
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

    private static float SelectLargestPositiveTime(
        float time1,
        float time2)
    {
        float selectedTime = float.PositiveInfinity;

        if (time1 > 0.0001f)
        {
            selectedTime = time1;
        }

        if (time2 > 0.0001f
            && (float.IsInfinity(selectedTime) || time2 > selectedTime))
        {
            selectedTime = time2;
        }

        return selectedTime;
    }

    private static bool IsFinite(float value)
    {
        return !float.IsNaN(value) && !float.IsInfinity(value);
    }
}
