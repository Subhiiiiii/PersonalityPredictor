from flask_wtf import FlaskForm
from wtforms import StringField,SelectField,SubmitField,IntegerField
from wtforms.validators import NumberRange


class Form(FlaskForm):
    tsa = IntegerField('Time Spent Alone',validators=[NumberRange(min=0, max=24, message="Hours must be between 0-24 hours")])
    sf = SelectField('Stage Fear', choices=[('No', 'No'), ('Unknown', 'Prefer Not to say'), ('Yes', 'Yes')])
    sea  = IntegerField('Social Event Attendance Per Month')
    go = IntegerField('Going Outside Per Week', validators=[NumberRange(min=0, max=7,message="Number of days between 0-7")])
    das = SelectField('Drained After Socializing', choices=[('No', 'No'), ('Unknown', 'Prefer Not to say'), ('Yes', 'Yes')])
    fcs = IntegerField('Friends Circle')
    pf = IntegerField('Post Frequency per Month')
    submit = SubmitField()
