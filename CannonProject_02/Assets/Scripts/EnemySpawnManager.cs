using UnityEngine;

public class EnemySpawnManager : MonoBehaviour
{
    [Header("Enemy")]
    [SerializeField] private EnemyLauncher enemyLauncher;

    [Header("Spawn Points")]
    [SerializeField] private Transform[] spawnPoints;

    private int currentSpawnIndex = -1;

    private void OnEnable()
    {
        if (enemyLauncher != null)
        {
            enemyLauncher.LauncherHit += HandleLauncherHit;
        }
    }

    private void OnDisable()
    {
        if (enemyLauncher != null)
        {
            enemyLauncher.LauncherHit -= HandleLauncherHit;
        }
    }

    private void Start()
    {
        SpawnAtDifferentPoint();
    }

    private void HandleLauncherHit(EnemyLauncher hitLauncher)
    {
        if (hitLauncher != enemyLauncher)
        {
            return;
        }

        SpawnAtDifferentPoint();
    }

    private void SpawnAtDifferentPoint()
    {
        if (enemyLauncher == null
            || spawnPoints == null
            || spawnPoints.Length == 0)
        {
            Debug.LogError(
                "EnemySpawnManager Inspector references are missing.",
                this);
            return;
        }

        int nextIndex = SelectDifferentRandomIndex();
        Transform selectedPoint = spawnPoints[nextIndex];

        if (selectedPoint == null)
        {
            Debug.LogError("Enemy spawn point is missing.", this);
            return;
        }

        currentSpawnIndex = nextIndex;
        enemyLauncher.SpawnAt(selectedPoint.position);
    }

    private int SelectDifferentRandomIndex()
    {
        if (spawnPoints.Length == 1)
        {
            return 0;
        }

        if (currentSpawnIndex < 0)
        {
            return Random.Range(0, spawnPoints.Length);
        }

        int randomIndex = Random.Range(0, spawnPoints.Length - 1);

        if (randomIndex >= currentSpawnIndex)
        {
            randomIndex++;
        }

        return randomIndex;
    }
}
