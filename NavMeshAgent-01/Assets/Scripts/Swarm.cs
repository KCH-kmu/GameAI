using UnityEngine;
using System.Collections;
using System.Collections.Generic;
using UnityEngine.SceneManagement;

public class Swarm : MonoBehaviour
{
    private const float EnemySpawnDelaySeconds = 5.0f;
    private const float AlignmentLookAheadSeconds = 0.5f;

    public enum SwarmRelation
    {
        Ally,
        Enemy,
        Neutral
    }

    public int droneCount = 20;
    public GameObject dronePrefab;

    [SerializeField]
    private SwarmRelation relation = SwarmRelation.Ally;

    private List<Drone> drones = new List<Drone>();
    private Transform leader;

    public SwarmRelation Relation => relation;

    void Awake()
    {
        FindPlayerInActiveScene();
    }

    private IEnumerator Start()
    {
        if (relation == SwarmRelation.Enemy)
            yield return new WaitForSeconds(EnemySpawnDelaySeconds);

        for (int i = 0; i < droneCount; i++)
            AddDrone();
    }

    void FixedUpdate()
    {
        drones.RemoveAll(drone => drone == null);

        if (drones.Count == 0)
            return;

        Vector3 swarmCenter = SwarmCenterAverage();
        Vector3 swarmMovement = SwarmMovementAverage();

        // Allies follow the player and enemies pursue the player.
        // Neutral swarms only use their own flocking movement.
        if (leader != null && relation != SwarmRelation.Neutral)
            swarmCenter = (leader.position + swarmCenter) / 2.0f;

        Vector3 targetPosition =
            swarmCenter + swarmMovement * AlignmentLookAheadSeconds;

        foreach (Drone drone in drones)
            drone.SetTargetPosition(targetPosition);
    }

    private void FindPlayerInActiveScene()
    {
        Scene activeScene = SceneManager.GetActiveScene();
        PlayerMove[] players = FindObjectsByType<PlayerMove>(
            FindObjectsInactive.Exclude,
            FindObjectsSortMode.None);

        foreach (PlayerMove player in players)
        {
            if (player.gameObject.scene == activeScene)
            {
                leader = player.transform;
                return;
            }
        }

        Debug.LogError(
            $"[{nameof(Swarm)}] The active scene does not contain a {nameof(PlayerMove)} component.",
            this);
    }

    private void AddDrone()
    {
        GameObject newDroneGO = Instantiate(dronePrefab);
        Drone newDrone = newDroneGO.GetComponent<Drone>();
        newDrone.Initialize(relation);
        drones.Add(newDrone);
    }

    private Vector3 SwarmCenterAverage()
    {
        // cohesion (swarm center point)
        Vector3 locationTotal = Vector3.zero;
        foreach (Drone drone in drones)
            locationTotal += drone.transform.position;

        return (locationTotal / (drones.Count));
    }

    private Vector3 SwarmMovementAverage()
    {
        // alignment (swarm direction average)
        Vector3 velocityTotal = Vector3.zero;
        foreach (Drone drone in drones)
            velocityTotal += drone.MovementVelocity;
        return (velocityTotal / (drones.Count));
    }
}
