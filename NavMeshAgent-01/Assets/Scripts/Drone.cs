using UnityEngine;
using UnityEngine.AI;

[RequireComponent(typeof(NavMeshAgent), typeof(Rigidbody))]
public class Drone : MonoBehaviour
{
    private NavMeshAgent navMeshAgent;
    private Rigidbody droneRigidbody;
    private Swarm.SwarmRelation relation = Swarm.SwarmRelation.Neutral;
    private bool isEliminated;

    public Vector3 MovementVelocity =>
        navMeshAgent != null ? navMeshAgent.velocity : Vector3.zero;

    void Awake()
    {
        navMeshAgent = GetComponent<NavMeshAgent>();
        droneRigidbody = GetComponent<Rigidbody>();

        // NavMeshAgent is the only component that controls movement.
        // The kinematic Rigidbody remains for solid contacts and trigger detection.
        droneRigidbody.useGravity = false;
        droneRigidbody.isKinematic = true;
    }

    public void Initialize(Swarm.SwarmRelation newRelation)
    {
        relation = newRelation;
    }

    public void SetTargetPosition(Vector3 targetPosition)
    {
        navMeshAgent.SetDestination(targetPosition);
    }

    private void OnCollisionEnter(Collision collision)
    {
        HandleContact(collision.collider);
    }

    private void OnTriggerEnter(Collider other)
    {
        HandleContact(other);
    }

    private void HandleContact(Collider other)
    {
        if (isEliminated)
            return;

        Drone otherDrone = other.GetComponentInParent<Drone>();
        if (otherDrone != null && otherDrone != this)
        {
            if (!otherDrone.isEliminated && IsAllyEnemyPair(otherDrone))
            {
                otherDrone.Eliminate();
                Eliminate();
            }

            return;
        }

        if (relation != Swarm.SwarmRelation.Enemy)
            return;

        PlayerMove player = other.GetComponentInParent<PlayerMove>();
        if (player != null && player.TryEliminate())
            Eliminate();
    }

    private bool IsAllyEnemyPair(Drone otherDrone)
    {
        return (relation == Swarm.SwarmRelation.Ally
                && otherDrone.relation == Swarm.SwarmRelation.Enemy)
            || (relation == Swarm.SwarmRelation.Enemy
                && otherDrone.relation == Swarm.SwarmRelation.Ally);
    }

    private void Eliminate()
    {
        if (isEliminated)
            return;

        isEliminated = true;
        Destroy(gameObject);
    }
}
