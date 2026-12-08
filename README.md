# Gesture Presentation Control Application

This application will allow users to control a slide presentation using a number of physical gestures.

- Jalen Hobbs
- Colin McDonald
- Joseph Wysocki

At M1 we implemented just a basic design and hade the tasks handler added to the code.  None of the gestures were added or working yet

At M2 we added a pointer and fist gesture.  The pointer was used for videos and the fist was used for closing the presentation.  The other two hand gestures weren't added.

At M3 the last two gestures were added.  These had to be changed for swiping to holding on either side do the difficulty of getting the code to work correctly.  The motion capture wasn't able to corrcetly read a swiping motion.  We also had some issues with the other gestures not having a cooldown.

At M4 we refined the code and fixed any issues. We added a cooldown so after each gesture there would be a delay before another gesture.  This fixed the issue where if you did a gesture like pointing it wouldn't immediately trigger again.  We also added a 3 second trigger to all gestures so none of them would be accidently triggered.
