"""Skill-card taxonomy distilled from the MMAU accident annotations.

The 9768 annotation JSONs contain exactly 109 distinct `short_cause_ground_truth`
strings (fixed cause templates of the form actor x failure-mode). They are
distilled into K=25 structured risk-skill cards. The mapping below is exact and
auditable: every observed cause string is explicitly assigned to one card; a
keyword fallback covers future unseen strings.

Card schema (the evolvable unit for the Stage-2 agents):
  skill_id          stable identifier
  group             coarse family (ego / other_vehicle / crossing / vru / environment)
  trigger           read by the Stage-2 SELECTION agent: which scene elements make
                    this card applicable (required agents, scene, ego state)
  risk_evolution    read by the injection encoder (SkillAgent): canonical
                    description of how the risk unfolds
  variants          paraphrases of risk_evolution; training samples one at random
                    so the encoder becomes smooth under text edits (the Stage-2
                    EVOLUTION agent edits text — representation must not jump on
                    rewording)
  severity_profile  qualitative onset/severity shape (evolvable knob)
  lineage           evolution bookkeeping: parent card, version, fitness log
"""

from arbwam.skills.base import SkillSpec


def _card(skill_id, group, agents, scene, ego_state, evolution, variants, severity):
    trigger = {"required_agents": agents, "scene": scene, "ego_state": ego_state}
    return {
        "skill_id": skill_id,
        "group": group,
        "trigger": trigger,
        "risk_evolution": evolution,
        "variants": variants,
        "severity_profile": severity,
        "lineage": {"parent": None, "version": 1, "fitness_log": []},
        "skill_spec": SkillSpec.from_legacy(
            trigger=trigger,
            risk_evolution=evolution,
            severity_profile=severity,
        ).to_dict(),
    }


SKILL_CARDS = [
    # ------------------------------------------------------------ ego-side (7)
    _card(
        "ego_speeding", "ego", [], "any road; worse on wet surface or curves",
        "speed high relative to traffic and conditions",
        "The ego vehicle travels too fast for the current traffic and road conditions, "
        "leaving too little braking distance; any slowdown or obstacle ahead closes faster "
        "than the ego can react, ending in a frontal collision or road departure.",
        ["Ego speed is excessive for the situation; the gap to whatever appears ahead "
         "shrinks rapidly and braking distance runs out, so the ego cannot stop in time.",
         "Because the ego drives faster than conditions allow, closing speed to slower "
         "traffic or a curve builds up until braking can no longer prevent impact.",
         "The ego's high speed leaves no safety margin: when traffic ahead slows or the "
         "road turns, the remaining distance is shorter than the stopping distance.",
         "Driving over a safe speed, the ego approaches hazards ahead too quickly; late "
         "braking cannot shed enough speed and the ego runs into the obstacle."],
        "gradual buildup of closing speed, abrupt final closure"),
    _card(
        "ego_vision_blocked", "ego",
        ["occluding object or vehicle", "hidden road user"],
        "occlusion ahead: parked vehicles, junction corner, glare, rain, crest",
        "normal speed with obstructed forward view",
        "The ego's forward view is blocked or degraded; a road user or obstacle hidden "
        "behind the occlusion is revealed only at close range, leaving no time to brake "
        "before the paths intersect.",
        ["An occlusion hides part of the road ahead; when the hidden vehicle or pedestrian "
         "emerges from behind it, the remaining distance is too short to stop.",
         "Because the ego cannot see past a visual obstruction, a conflict agent appears "
         "suddenly at short range; braking starts too late and impact becomes unavoidable.",
         "Sight lines ahead are cut off; the danger stays invisible until it enters the "
         "ego's path nearby, so the ego reacts late and cannot avoid the crash.",
         "The blocked or blurred view delays detection of an approaching road user; by the "
         "time it becomes visible the gap is minimal and the collision develops in seconds."],
        "hidden risk, sudden onset with very short reaction window"),
    _card(
        "ego_distracted", "ego", [], "any road with developing traffic ahead",
        "inattentive driver, unchanged speed and course",
        "The ego driver is inattentive, so the vehicle keeps its speed and course while "
        "the traffic ahead changes; the growing conflict goes unnoticed until it is too "
        "late to brake or steer away.",
        ["Distraction delays the ego's response: hazards ahead build up gradually while "
         "the ego fails to slow, and the late reaction cannot prevent the impact.",
         "With attention off the road, the ego drifts into a developing conflict and only "
         "reacts when the collision is already imminent.",
         "The inattentive ego misses early warning cues; its unchanged trajectory "
         "converges with another road user until evasive action comes too late.",
         "Because the ego driver is not watching, an avoidable situation ahead matures "
         "into an emergency; braking begins far too late and the crash follows."],
        "slow buildup, missed cues, late abrupt reaction"),
    _card(
        "ego_out_of_control", "ego", [], "any; often slippery surface or high speed in curve",
        "trajectory becoming unstable, skid or oversteer",
        "The ego vehicle loses control - skidding, oversteering, or failing to hold its "
        "lane; its trajectory diverges from the intended path and it slides toward other "
        "traffic, the curb, or off the road.",
        ["Control of the ego degrades; the vehicle no longer follows the intended line, "
         "yaw builds, and it veers across the lane toward a collision.",
         "The ego starts to skid or swerve beyond recovery; its path becomes unstable and "
         "sweeps into adjacent lanes or the road edge, ending in impact.",
         "Losing grip or stability, the ego cannot hold its trajectory; the vehicle slides "
         "or spins and strikes whatever lies along the uncontrolled path.",
         "The ego's motion turns erratic and uncorrectable, drifting off the intended "
         "course until it hits a barrier, curb, or nearby vehicle."],
        "rapid destabilization once initiated, trajectory divergence"),
    _card(
        "ego_unyielding_turn", "ego", ["vehicle or rider in target path"],
        "junction, lane change, or signalized intersection",
        "ego turning, merging, or entering against right of way",
        "While turning or changing lanes, the ego fails to yield or misjudges the gap to "
        "traffic in the target path; the paths overlap and the ego cuts into another road "
        "user's course, causing a collision.",
        ["The ego initiates a turn or lane change without securing right of way; a vehicle "
         "already in that lane closes in and the two trajectories intersect.",
         "Misjudging distance or missing an approaching vehicle, the ego moves into a "
         "crossing or adjacent path; the other party cannot avoid it and impact develops.",
         "During the ego's turn or merge, an unnoticed road user occupies the target "
         "space; the ego's maneuver crosses their path and the conflict becomes a crash.",
         "The ego enters a junction or adjacent lane against traffic that has priority; "
         "the gap it assumed does not exist and the vehicles converge to collision."],
        "conflict created by ego maneuver, closes within the maneuver duration"),
    _card(
        "ego_evasive_swerve", "ego", ["primary obstacle", "traffic in escape lane"],
        "obstacle appearing in ego lane with occupied adjacent lane",
        "emergency braking plus abrupt steering",
        "To avoid a sudden obstacle, the ego brakes hard and swerves into an adjacent "
        "lane; the emergency maneuver trades one conflict for another, destabilizing the "
        "ego or cutting into traffic beside it.",
        ["An obstacle forces the ego into an abrupt evasive lane change; the swerve is too "
         "sharp or the neighboring lane is occupied, so a secondary collision follows.",
         "The ego dodges something in its path with a sudden steering input; the escape "
         "path is not clear and the ego collides with adjacent traffic or objects.",
         "Emergency avoidance sends the ego across lane lines at speed; stability or "
         "spacing is lost and the maneuver itself produces the crash.",
         "Swerving away from an immediate hazard, the ego enters occupied space or exceeds "
         "its grip limits, turning the avoidance into a new accident."],
        "two-phase: sudden trigger then secondary conflict within 1-2 s"),
    _card(
        "ego_rear_ended", "ego", ["following vehicle closing fast"],
        "ego slowing or stopped in lane, tailgating traffic behind",
        "decelerating or stationary",
        "A vehicle behind closes in too fast on the ego; when the ego slows or stops, the "
        "follower cannot brake in time and strikes the ego from behind, pushing it forward.",
        ["The following car tails the ego too closely; an ego deceleration triggers a rear "
         "impact that jolts the ego toward the traffic ahead.",
         "Traffic behind approaches with excess closing speed; the ego is hit from the "
         "rear and shoved along its lane, possibly into other vehicles.",
         "The rear vehicle reacts late to the ego's braking; the gap collapses and the ego "
         "takes an impact from behind.",
         "As the ego slows, the car behind fails to match; the distance vanishes and a "
         "rear-end collision transfers momentum into the ego."],
        "risk from behind, sudden impact after ego deceleration"),

    # ---------------------------------------------------- other-vehicle (9)
    _card(
        "other_sudden_stop", "other_vehicle", ["lead vehicle"],
        "following situation in lane", "normal following distance",
        "The vehicle directly ahead brakes sharply or stops without warning; the gap to "
        "the ego collapses and the ego must brake at its limit, risking a rear-end "
        "collision.",
        ["Leading traffic decelerates abruptly; the ego's headway disappears within "
         "moments and only immediate maximum braking can prevent striking it.",
         "The car in front suddenly slows or halts; closing speed spikes and the ego runs "
         "out of stopping distance behind it.",
         "Without warning the lead vehicle stops; the space cushion evaporates and the ego "
         "faces an imminent rear-end impact.",
         "A sharp brake by the vehicle ahead turns normal following into an emergency; the "
         "ego's braking may not shed speed fast enough to avoid contact."],
        "sudden onset, headway collapse within 1-3 s"),
    _card(
        "other_out_of_control", "other_vehicle", ["unstable nearby vehicle"],
        "any road", "normal driving near erratic vehicle",
        "Another vehicle nearby loses control - skidding, swerving, or overturning; its "
        "unpredictable trajectory sweeps across lanes and can enter the ego's path at any "
        "moment.",
        ["A nearby vehicle's motion turns unstable; it slides or spins out of its lane and "
         "its path may cut across the ego's course without warning.",
         "An out-of-control vehicle veers erratically; lanes no longer constrain it and "
         "the ego's path lies within its possible sweep.",
         "Losing stability, another vehicle departs from its lane in an unpredictable arc "
         "that threatens to intersect the ego's trajectory.",
         "A skidding or tumbling vehicle nearby scatters across the roadway; the ego must "
         "anticipate its path invading the ego lane."],
        "erratic, high-uncertainty trajectory, potential sudden intrusion"),
    _card(
        "other_speeding", "other_vehicle", ["fast-approaching vehicle"],
        "any road", "normal driving with abnormal closing speed nearby",
        "Another vehicle travels far too fast for the conditions; it cannot stop or steer "
        "within the available space, and its excessive closing speed creates a collision "
        "course with surrounding traffic including the ego.",
        ["A speeding vehicle approaches with abnormal closing velocity; its braking "
         "distance exceeds the space available and a conflict develops.",
         "Excess speed leaves another road user unable to react within the road geometry; "
         "its trajectory converges on other vehicles faster than they can respond.",
         "A vehicle moving well above a safe speed overtakes events on the road; it fails "
         "to slow where needed and turns a routine situation into an impact.",
         "Because the other vehicle is going too fast, corners and gaps that normal "
         "traffic handles become impossible for it, and its path ends in collision."],
        "fast approach, conflict matures at the other vehicle's speed"),
    _card(
        "other_unyielding_turn", "other_vehicle", ["turning or merging vehicle"],
        "junction, merge, or multi-lane road", "ego or others hold right of way",
        "A nearby vehicle turns, merges, or changes lanes without yielding; it fails to "
        "notice traffic with right of way and cuts across an occupied path, forcing an "
        "abrupt conflict.",
        ["Another vehicle swings into a turn or lane change while ignoring approaching "
         "traffic; its path slices through the lane the ego or others occupy.",
         "Without checking or yielding, a vehicle enters a crossing or adjacent lane; the "
         "road user already there has no room and the trajectories collide.",
         "A turning or merging vehicle misjudges gaps and claims space that is not free; "
         "the cut-in forces emergency reactions and can end in impact.",
         "Failing to give way, a nearby vehicle crosses into an occupied path mid-turn or "
         "mid-merge, creating a sudden intersection of trajectories."],
        "cut-in style onset, conflict closes within the other's maneuver"),
    _card(
        "other_inattentive", "other_vehicle", ["unreacting nearby vehicle"],
        "any road with a developing situation the other should react to",
        "ego near a vehicle that shows no reaction",
        "The driver of a nearby vehicle is distracted or has a blocked view; the vehicle "
        "fails to react to the situation ahead of it and drifts or continues into a "
        "conflict it should have avoided.",
        ["A nearby vehicle shows no reaction to developing traffic - its driver is "
         "inattentive or cannot see; its unchanged course runs into an occupied space.",
         "Because its driver is distracted or vision-impaired, another vehicle misses "
         "obvious cues and keeps closing on an obstacle or road user until impact.",
         "An inattentive nearby driver lets the vehicle continue blindly; late, abrupt "
         "reactions replace early ones and the conflict escalates to collision.",
         "A vehicle whose driver is not watching the road maintains speed into a hazard; "
         "when the correction finally comes it is too late."],
        "slow drift into conflict, no early correction"),
    _card(
        "other_red_light", "other_vehicle", ["signal-violating crosser"],
        "signalized junction, ego proceeding on green",
        "ego crossing the junction with right of way",
        "A vehicle or motorcycle runs a red light and enters the junction against the "
        "signal; it crosses the released traffic streams at speed, and the ego's path "
        "through the intersection is directly threatened.",
        ["Against a red signal, another road user charges into the intersection; cross "
         "traffic moving on green - including the ego - suddenly shares its path.",
         "A red-light runner appears in the junction from a crossing arm; its unlawful "
         "entry intersects lawful trajectories with little warning.",
         "Ignoring the signal, a vehicle bursts across the intersection; vehicles "
         "proceeding legally must brake or swerve as its path cuts theirs.",
         "The signal-violating vehicle enters against the light at speed; its crossing "
         "course collides with the streams that have right of way."],
        "perpendicular intrusion at speed, very short warning"),
    _card(
        "other_reversing", "other_vehicle", ["reversing vehicle"],
        "parking exit, roadside, T-junction", "ego approaching from behind the reverser",
        "A vehicle ahead reverses without noticing traffic behind it; it backs into the "
        "roadway toward the ego or others, and the shrinking gap closes into a collision "
        "unless someone stops.",
        ["Without checking behind, a vehicle backs out into the road; its reverse path "
         "expands into the lane where the ego or others are moving.",
         "A reversing vehicle fails to see approaching traffic; the distance between its "
         "rear and the oncoming vehicles closes steadily to impact.",
         "Backing up blind, the vehicle intrudes into occupied roadway; approaching road "
         "users must stop before its path swallows theirs.",
         "The vehicle rolls backward into the travel lane unaware of what is behind; the "
         "conflict grows as it keeps reversing toward the moving traffic."],
        "slow but persistent closure, low speed high certainty"),
    _card(
        "other_evasive_swerve", "other_vehicle", ["swerving vehicle", "its obstacle"],
        "adjacent lane traffic with an obstacle in the other's lane",
        "ego beside or behind a vehicle that must dodge",
        "A nearby vehicle swerves suddenly to avoid something in its lane; the emergency "
        "lane change intrudes into adjacent traffic - potentially the ego's lane - with no "
        "warning.",
        ["Dodging an obstacle, another vehicle cuts abruptly into the neighboring lane; "
         "whoever is there, including the ego, faces a sudden intruding trajectory.",
         "An emergency avoidance by a nearby vehicle sends it across lane markings without "
         "signaling; adjacent traffic must react instantly to the cut-in.",
         "A vehicle escapes its own hazard by swerving; its evasive path claims space in "
         "the next lane and creates a secondary conflict there.",
         "Sudden evasive steering by another vehicle projects it sideways into occupied "
         "lanes, converting its avoided hazard into a new collision risk."],
        "chained hazard: sudden lateral intrusion after hidden trigger"),
    _card(
        "other_overtaking", "other_vehicle", ["overtaking vehicle"],
        "two-way road or multi-lane with tight gaps", "ego overtaken or oncoming",
        "A vehicle overtakes aggressively without ensuring clear space; it pulls alongside "
        "or cuts back in too early, squeezing the overtaken traffic and creating side or "
        "frontal conflict.",
        ["During an unsafe overtake, another vehicle occupies the opposing or adjacent "
         "lane and returns too sharply, clipping into the space of the vehicle it passed.",
         "An overtaking vehicle misjudges gaps; mid-pass it converges with oncoming or "
         "parallel traffic and forces emergency reactions.",
         "The passing maneuver is launched without room to complete it; the overtaker "
         "squeezes between vehicles and contact or forced swerves follow.",
         "A vehicle pulls out to pass where it should not; its lane occupation and abrupt "
         "cut-back generate conflict with both the passed and oncoming traffic."],
        "extended maneuver with squeeze at the cut-back moment"),

    # ------------------------------------------------------------ crossing (2)
    _card(
        "crossing_unaware", "crossing", ["crossing vehicle, motorcycle, or cyclist"],
        "junction, side-road exit, or mid-block crossing",
        "ego in through lane at speed",
        "A vehicle, motorcycle, or cyclist crosses the road without noticing approaching "
        "traffic; its crossing path intersects the through lane at a right angle, and the "
        "closing conflict leaves little time to brake.",
        ["From a side road or median, a crossing road user enters the carriageway unaware "
         "of oncoming vehicles; its perpendicular path cuts the through traffic's course.",
         "A crossing vehicle or rider misjudges or never sees the approaching traffic; it "
         "proceeds across the lanes and the gap to the through vehicles collapses.",
         "Unaware of the traffic bearing down, a road user crosses the roadway; the "
         "intersection of paths tightens quickly into an unavoidable conflict.",
         "The crossing party commits to traversing the road while through traffic "
         "approaches; the lateral path meets the longitudinal one at speed."],
        "perpendicular geometry, conflict point fixed, short closure"),
    _card(
        "pedestrian_crossing", "crossing", ["pedestrian"],
        "crosswalk, mid-block, or junction; possibly against signal",
        "ego approaching the crossing point",
        "A pedestrian steps into the roadway without watching traffic - possibly "
        "mid-block, against a signal, or impaired; the walking path crosses the ego's lane "
        "and the short distance leaves minimal reaction time.",
        ["Unaware of approaching vehicles, a pedestrian enters the driving lane; the ego's "
         "path and the walking line intersect within a short, closing distance.",
         "A pedestrian crosses where or when they should not; they appear in the lane at "
         "close range and braking distance may not suffice.",
         "Stepping off into traffic without checking, the pedestrian's crossing converges "
         "with the ego's trajectory in seconds.",
         "The pedestrian commits to crossing against the flow of traffic; the ego closes "
         "on the crossing point faster than the pedestrian clears it."],
        "slow-moving target, fast-closing ego, severe outcome"),

    # ----------------------------------------------------------------- vru (1)
    _card(
        "vru_on_motorway", "vru", ["pedestrian or cyclist on high-speed road"],
        "motorway or high-speed arterial", "ego at highway speed",
        "A pedestrian or cyclist lingers on a high-speed roadway where they should not be; "
        "fast traffic weaves around the slow, exposed road user, and any late detection "
        "ends in severe conflict.",
        ["On a road meant for fast vehicles, a pedestrian or cyclist occupies the lane; "
         "approaching traffic detects the slow obstacle late and must brake or swerve.",
         "A vulnerable road user travels along or stands in the motorway lane; the speed "
         "gap to traffic is extreme and closing distances vanish quickly.",
         "The exposed person or cyclist remains in the high-speed lane; each arriving "
         "vehicle faces a sudden slow obstacle where none is expected.",
         "Fast traffic encounters a pedestrian or cyclist in its lane; the anomaly is "
         "spotted late, and avoidance requires emergency maneuvers."],
        "persistent hazard, per-vehicle sudden encounters at high speed"),

    # ---------------------------------------------------------- environment (5)
    _card(
        "falling_cargo_debris", "environment",
        ["falling or fallen object", "possibly a loaded truck"],
        "any road; often behind a loaded truck or under structures",
        "ego approaching an obstructed stretch",
        "Cargo, debris, or a falling object enters the roadway - goods dropping from a "
        "truck, a collapsing tree or pole, or obstacles lying ahead; the ego's lane is "
        "suddenly obstructed at short notice.",
        ["Objects fall or lie on the road - spilled cargo or a toppled structure; the "
         "obstruction appears in the lane with little warning and forces braking or "
         "swerving.",
         "Something drops from a vehicle ahead or collapses onto the road; the ego's clear "
         "path turns into an obstacle field within moments.",
         "The lane ahead becomes blocked by fallen or falling material; the ego must avoid "
         "an unexpected stationary hazard at speed.",
         "Debris or lost cargo occupies the roadway ahead; late visibility of the low "
         "obstacle leaves minimal time to react."],
        "instantaneous appearance of static obstacle"),
    _card(
        "equipment_failure", "environment", ["vehicle with failing tire or wheel"],
        "any road, often highway speed", "ego near the failing vehicle",
        "A nearby vehicle suffers mechanical failure - a tire bursts or a wheel detaches; "
        "the vehicle abruptly destabilizes and its parts or its own body become "
        "uncontrolled hazards on the road.",
        ["A blowout or detached wheel strikes a nearby vehicle; it lurches unpredictably "
         "and loose components fly or roll into the surrounding lanes.",
         "Mechanical failure suddenly degrades another vehicle's control; both the "
         "swerving vehicle and its shed parts threaten adjacent traffic.",
         "A tire failure converts a normal vehicle into an erratic obstacle; its "
         "trajectory and debris field endanger the ego's path.",
         "When the nearby vehicle's tire or wheel fails, it veers and scatters debris; the "
         "ego faces both the unstable vehicle and the objects it loses."],
        "no warning, dual hazard of vehicle plus debris"),
    _card(
        "road_surface_hazard", "environment", [],
        "damaged or slippery pavement: potholes, bumps, water, sand",
        "ego or others passing over the defect",
        "The road surface itself is hazardous - potholes, bumps, water, or sand reduce "
        "grip and stability; vehicles passing over it bounce, slide, or lose traction, and "
        "trajectories become unreliable.",
        ["Degraded pavement or a slippery patch disturbs vehicles that cross it; wheels "
         "lose grip or deflect, and paths deviate unexpectedly.",
         "A surface defect ahead - hole, bump, or low-friction film - destabilizes traffic "
         "at speed; the ego or others may bounce or slide off line.",
         "The compromised road surface undermines control; steering and braking responses "
         "weaken just where the hazard demands them.",
         "Passing over the damaged or slick surface, vehicles lose stability and their "
         "trajectories scatter from the intended lanes."],
        "location-fixed hazard, effect scales with speed"),
    _card(
        "animal_intrusion", "environment", ["animal"],
        "road sections adjoining open land", "ego at speed",
        "An animal darts into the roadway without warning; its erratic movement crosses "
        "the ego's lane at close range, forcing sudden braking or swerving with secondary "
        "risks.",
        ["A crossing animal appears suddenly in the lane; its unpredictable path forces "
         "the ego into emergency braking or evasive steering.",
         "Without warning an animal enters the road; the ego must react instantly to a "
         "small, fast, erratic obstacle.",
         "The animal's dash across the carriageway intersects the ego's path; avoidance "
         "maneuvers risk destabilizing the ego or hitting other traffic.",
         "An animal bolts across at short range; braking distance is marginal and the "
         "swerve options are constrained by surrounding traffic."],
        "sudden erratic intrusion, secondary maneuver risk"),
    _card(
        "door_opening", "environment", ["parked vehicle with opening door"],
        "roadside parking row, ego or riders passing close",
        "passing parked vehicles with small lateral clearance",
        "A door of a parked vehicle swings open into the traffic lane; the sudden "
        "protrusion blocks part of the lane, and passing traffic - cyclists, motorcycles, "
        "or the ego - has almost no time to avoid it.",
        ["From the parked row, a car door opens into moving traffic; the lane narrows "
         "instantly and passing road users must swerve or strike it.",
         "A parked vehicle's door extends into the roadway just as traffic passes; the "
         "abrupt obstacle appears within the passing clearance.",
         "The opening door claims the edge of the travel lane without warning; whoever is "
         "passing at that moment faces an immediate obstruction.",
         "As traffic flows past parked cars, a door swings out; the sudden intrusion into "
         "the lane leaves no room for the closest passer."],
        "instantaneous lateral obstruction at passing distance"),

    # --------------------------------------------------------------- narrow (1)
    _card(
        "narrow_road_conflict", "other_vehicle", ["opposing or merging vehicle"],
        "narrow road or constricted passage fitting one vehicle",
        "ego negotiating the narrow section",
        "On a narrow road, two road users approach a passage that fits only one; neither "
        "yields in time, the lateral clearance disappears, and the vehicles squeeze into "
        "scraping or head-on conflict.",
        ["The road narrows to a single usable path while traffic approaches from both "
         "ends; without one side yielding, the meeting point becomes a collision.",
         "Two vehicles contest a narrow passage; margins shrink as both advance and the "
         "remaining width no longer fits them side by side.",
         "In a constricted section, opposing or merging traffic fails to negotiate "
         "priority; clearance runs out mid-passage.",
         "Neither party gives way on the narrow stretch; the closing geometry leaves no "
         "lateral escape and contact follows."],
        "slow geometric squeeze, low speed but unavoidable once committed"),
]

CARD_INDEX = {c["skill_id"]: i for i, c in enumerate(SKILL_CARDS)}


def _norm(s: str) -> str:
    return " ".join(s.lower().replace(".", " ").split())


# Exact mapping of every observed short_cause_ground_truth (109 distinct strings
# across all 9768 annotations) to a skill card. Keys are _norm()-alized.
CAUSE_TO_CARD = {_norm(k): v for k, v in {
    # ego side ---------------------------------------------------------------
    "Ego-car drives too fast and the braking distance is short": "ego_speeding",
    "Ego-car drives too fast in rainy and snowy day": "ego_speeding",
    "Ego-car turns too fast": "ego_speeding",
    "The ego-car's vision is blocked or blurred, and there is no time to brake": "ego_vision_blocked",
    "The hood pops of ego-car open when driving": "ego_vision_blocked",
    "Ego-car driver is in distracted driving": "ego_distracted",
    "Ego-car is out of control": "ego_out_of_control",
    "Ego-car turns or changes lanes without giving way to normal vehicles in the lane": "ego_unyielding_turn",
    "Ego-car does not notice the vehicle when turning or changing lanes": "ego_unyielding_turn",
    "Ego-car does not notice the motorcycle when turning": "ego_unyielding_turn",
    "Ego-car does not notice the truck when turning or changing lanes": "ego_unyielding_turn",
    "Ego-car does not notice the pedestrians when turning": "ego_unyielding_turn",
    "Ego-car does not notice the cyclists when turning": "ego_unyielding_turn",
    "Ego-car driver fail to estimate the accurate distance when turning": "ego_unyielding_turn",
    "Ego-car runs red light": "ego_unyielding_turn",
    "Ego-car evades other vehicles, pedestrians or objects and changes lanes emergently": "ego_evasive_swerve",
    "Ego-car is rear ended by the rear car": "ego_rear_ended",
    "The vehicle is hitted by rear car": "other_sudden_stop",
    "Ego-car does not give the way at narrow road": "narrow_road_conflict",
    "Ego-car hits the object falling from the front vehicles": "falling_cargo_debris",
    # other: sudden stop -----------------------------------------------------
    "The vehicle in front of ego-car decelerates or stops suddenly": "other_sudden_stop",
    "The vehicle ahead decelerates or stops suddenly": "other_sudden_stop",
    "The truck ahead decelerates or stops suddenly": "other_sudden_stop",
    "The truck brakes emergently": "other_sudden_stop",
    "The vehicle brakes emergently": "other_sudden_stop",
    "Cyclist brakes emergently": "other_sudden_stop",
    "The motorcycle decelerates or stops suddenly": "other_sudden_stop",
    # other: out of control --------------------------------------------------
    "vehicles are out of control": "other_out_of_control",
    "the truck is out of control": "other_out_of_control",
    "Motorcycle is out of control": "other_out_of_control",
    "The motorcycle tire is locked due to emergency braking": "other_out_of_control",
    "Motorcycle driver is panic": "other_out_of_control",
    "Cyclist hits the road curb": "other_out_of_control",
    # other: speeding --------------------------------------------------------
    "vehicles drive too fast with short braking distance": "other_speeding",
    "Motorcycle drives too fast with a short braking distance": "other_speeding",
    "The vehicle drives too fast with overspeed": "other_speeding",
    "The vehicle drives too fast in rainy and snowy day": "other_speeding",
    "The truck drives too fast with overspeed": "other_speeding",
    "The truck drives too fast in rainy and snowy day": "other_speeding",
    "The vehicle turns too fast": "other_speeding",
    "The truck turns too fast": "other_speeding",
    # other: unyielding turn / merge -----------------------------------------
    "vehicles do not give way to normal driving vehicles when turning or changing lanes": "other_unyielding_turn",
    "vehicles do not notice the coming vehicles when turning or changling lanes": "other_unyielding_turn",
    "the truck does not notice the coming vehicles when turning or changling lanes": "other_unyielding_turn",
    "The truck do not give way to normal driving vehicles when turning or changing lanes": "other_unyielding_turn",
    "Motorcycle does not notice the other vehicles when turning or changing lanes": "other_unyielding_turn",
    "vehicles do not notice the motorcycles when turning or changling lanes": "other_unyielding_turn",
    "vehicles do not notice the coming trucks when turning or changling lanes": "other_unyielding_turn",
    "vehicles do not notice the pedestrians when turning or changling lanes": "other_unyielding_turn",
    "vehicles do not notice the cyclists when turning or changling lanes": "other_unyielding_turn",
    "the truck does not notice the coming motorcycles when turning or changling lanes": "other_unyielding_turn",
    "the truck does not notice the coming pedestrians when turning or changling lanes": "other_unyielding_turn",
    "the truck does not notice the coming cyclists when turning or changling lanes": "other_unyielding_turn",
    "The vehicle driver does not estimate the accurate distance when turning": "other_unyielding_turn",
    "The truck driver does not estimate the accurate distance when turning": "other_unyielding_turn",
    "vehicles turn around at the crosswalk or solid line": "other_unyielding_turn",
    "Cyclist does not notice the other cyclist when turning or changing lanes": "other_unyielding_turn",
    # other: inattentive / vision --------------------------------------------
    "The vehicle driver is in distracted driving": "other_inattentive",
    "vehicles's vision are blocked and there is no time to brake": "other_inattentive",
    "The truck driver is in distracted driving": "other_inattentive",
    "Motorcycle driver is inattentive": "other_inattentive",
    "The motorcycle's vision is blocked or blurred, and there is no time to brake": "other_inattentive",
    "the truck's vision is blocked and there is no time to brake": "other_inattentive",
    "The cyclist' vision is blocked, and there is no time to brake": "other_inattentive",
    # other: red light -------------------------------------------------------
    "vehicles run red light": "other_red_light",
    "Motorcycle runs the red light": "other_red_light",
    "the truck runs red light": "other_red_light",
    # other: reversing -------------------------------------------------------
    "The vehicle does not notice the vehicles when reversing": "other_reversing",
    "The truck does not notice other vehicles when reversing": "other_reversing",
    "The vehicle does not notice the pedestrians when reversing": "other_reversing",
    # other: evasive swerve --------------------------------------------------
    "The vehicle evades other vehicles, pedestrians or objects and changes lanes emergently": "other_evasive_swerve",
    "The truck evades other vehicles, pedestrians or objects and changes lanes emergently": "other_evasive_swerve",
    "Motorcycle evades other vehicles, pedestrians or objects and changes lanes emergently": "other_evasive_swerve",
    # other: overtaking ------------------------------------------------------
    "The vehicle overtakes without giving the way to the normal running vehicle": "other_overtaking",
    "The vehicle overtakes when turning": "other_overtaking",
    "The vehicle changes lanes quickly after overtaking": "other_overtaking",
    "The vehicle overtakes another vehicle in overtaking": "other_overtaking",
    "The truck overtakes the normally moving vehicle": "other_overtaking",
    "The truck overtakes when turning": "other_overtaking",
    # crossing ---------------------------------------------------------------
    "The vehicles does not notice the coming vehicles when crossing the road": "crossing_unaware",
    "Motorcycle does not notice the coming vehicles when crossing the road": "crossing_unaware",
    "the truck does not notice the coming vehicles when crossing the road": "crossing_unaware",
    "Cyclist does not notice the coming vehicles when crossing the road": "crossing_unaware",
    "Cyclist runs the red light": "crossing_unaware",
    "Pedestrian does not notice the coming vehicles when crossing the street.": "pedestrian_crossing",
    "Pedestrian runs the red light": "pedestrian_crossing",
    "Pedestrian is drunk": "pedestrian_crossing",
    "Pedestrian falls down in the avoidance of vehicles": "pedestrian_crossing",
    # vru --------------------------------------------------------------------
    "Pedestrian moves or stays on the motorway": "vru_on_motorway",
    "Cyclist drives on the motorway for a long time": "vru_on_motorway",
    # environment ------------------------------------------------------------
    "The goods on the truck fall": "falling_cargo_debris",
    "The goods on the vehicle fall": "falling_cargo_debris",
    "The vehicle hits the objects falling from the front vehicles": "falling_cargo_debris",
    "Other obstacles on the road": "falling_cargo_debris",
    "The tree fall suddenly": "falling_cargo_debris",
    "Pole collapses": "falling_cargo_debris",
    "The truck height exceeds the height limit": "falling_cargo_debris",
    "truck tires fall off when driving": "equipment_failure",
    "vehicle tires fall off when driving": "equipment_failure",
    "truck tire bursts when driving": "equipment_failure",
    "vehicle tire bursts when driving": "equipment_failure",
    "The road has potholes or bumps and is uneven": "road_surface_hazard",
    "Water or sand on the pavement reduces the friction": "road_surface_hazard",
    "Animals cross the road suddenly": "animal_intrusion",
    "The vehicle does not notice the vehicles when open the car door": "door_opening",
    "The vehicle does not notice the motorcycles when open the car door": "door_opening",
    "The vehicle does not notice the cyclies when open the car door": "door_opening",
    "The vehicle does not give the way to other road participants in narrow road": "narrow_road_conflict",
    "The road is too narrow to pass": "narrow_road_conflict",
}.items()}

# Ordered keyword fallback for cause strings not in the exact map.
_KEYWORD_RULES = (
    ("open the car door", None, "door_opening"),
    ("narrow", None, "narrow_road_conflict"),
    ("motorway", None, "vru_on_motorway"),
    ("red light", "pedestrian", "pedestrian_crossing"),
    ("red light", "ego", "ego_unyielding_turn"),
    ("red light", None, "other_red_light"),
    ("revers", None, "other_reversing"),
    ("crossing the", "pedestrian", "pedestrian_crossing"),
    ("crossing the", None, "crossing_unaware"),
    ("pedestrian", None, "pedestrian_crossing"),
    ("animal", None, "animal_intrusion"),
    ("tire", None, "equipment_failure"),
    ("fall", None, "falling_cargo_debris"),
    ("obstacle", None, "falling_cargo_debris"),
    ("pothole", None, "road_surface_hazard"),
    ("water or sand", None, "road_surface_hazard"),
    ("out of control", "ego", "ego_out_of_control"),
    ("out of control", None, "other_out_of_control"),
    ("evades", "ego", "ego_evasive_swerve"),
    ("evades", None, "other_evasive_swerve"),
    ("overtak", None, "other_overtaking"),
    ("rear", "ego", "ego_rear_ended"),
    ("decelerates or stops", None, "other_sudden_stop"),
    ("brakes emergently", None, "other_sudden_stop"),
    ("vision", "ego", "ego_vision_blocked"),
    ("vision", None, "other_inattentive"),
    ("distracted", "ego", "ego_distracted"),
    ("distracted", None, "other_inattentive"),
    ("inattentive", None, "other_inattentive"),
    ("too fast", "ego", "ego_speeding"),
    ("too fast", None, "other_speeding"),
    ("overspeed", None, "other_speeding"),
    ("turn", "ego", "ego_unyielding_turn"),
    ("turn", None, "other_unyielding_turn"),
    ("give way", None, "other_unyielding_turn"),
    ("give the way", None, "other_unyielding_turn"),
)


def card_of_cause(cause: str) -> "str | None":
    """Map a short_cause_ground_truth string to a skill_id (None if unmappable)."""
    n = _norm(cause)
    if n in CAUSE_TO_CARD:
        return CAUSE_TO_CARD[n]
    for kw, actor, card in _KEYWORD_RULES:
        if kw in n and (actor is None or actor in n):
            return card
    return None
